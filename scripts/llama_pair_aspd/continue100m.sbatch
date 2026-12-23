#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -euo pipefail
umask 077
if [[ "${1:-}" == --help || "$#" -lt 7 ]]; then
    printf '%s\n' 'Usage: continue100m.sbatch {corpus|train} ROOT ORIGINAL MODELS EXCLUSIONS COMMIT LOCKED_ENV --storage-root PATH [...]'
    [[ "${1:-}" == --help ]]
    exit
fi
phase=$1
root=$2
original=$3
models=$4
exclusions=$5
expected_commit=$6
export PATH="$7/bin:$PATH"
shift 7
storage=("$@")
test "$(git rev-parse HEAD)" = "$expected_commit"
config=configs/llama_four_aspd/experiment_f/base_finance_100m_continuation.json
prior=configs/llama_four_aspd/experiment_f/base_finance_10m_exploratory.json
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8

check_capacity() {
    python - "$root" <<'PY'
import json
import sys
from pathlib import Path

from aspd.multimodel.llama_four.settings import digest

root = Path(sys.argv[1])
record = json.loads((root / "corpus-capacity.json").read_text())
if record["status"] != "CAPACITY_PASS" or record["manifest_sha256"] != digest(root / "aligned.json"):
    raise ValueError("Corpus capacity must pass at the exact 100M corpus identity")
PY
}

case "$phase" in
    corpus)
        export CUDA_VISIBLE_DEVICES=
        python -m scripts.llama_pair_aspd.extend_corpus \
            --first "$original/wikitext.parquet" --second "$root/wikitext-second.parquet" \
            --original "$original/articles.jsonl" --manifest "$original/aligned.json" \
            --exclusions "$exclusions" --output "$root/articles.jsonl"
        python -m aspd.multimodel.llama_four prepare --config "$config" --model-root "$models" \
            --input "$root/articles.jsonl" --exclusions "$exclusions" --output "$root/aligned.sqlite" \
            --max-database-bytes 19327352832 "${storage[@]}"
        python -m aspd.multimodel.llama_four.corpus_audit qualify --config "$config" \
            --corpus "$root/aligned.sqlite" --output "$root/corpus-capacity.json"
        check_capacity
        python -m scripts.llama_pair_aspd.continue_run --config "$config" --previous-config "$prior" \
            --original "$original" --corpus "$root/aligned.sqlite" --output "$root/run"
        ;;
    train)
        deadline=${ASPD_JOB_DEADLINE_EPOCH:-${SLURM_JOB_END_TIME:-}}
        if [[ -z "$deadline" && -n "${SLURM_JOB_ID:-}" ]]; then
            info="$(scontrol show job "$SLURM_JOB_ID" --oneliner)"
            [[ "$info" =~ EndTime=([^[:space:]]+) ]]
            deadline="$(date -d "${BASH_REMATCH[1]}" +%s)"
        fi
        [[ "$deadline" =~ ^[0-9]+$ ]]
        check_capacity
        receipt="$root/native-${SLURM_JOB_ID:?}.json"
        python -m aspd.multimodel.llama_four verify-models --config "$config" \
            --model-root "$models" --device cuda:0 --output "$receipt" --execute
        torchrun --standalone --nproc-per-node=2 -m aspd.multimodel.llama_four train \
            --config "$config" --model-root "$models" --corpus "$root/aligned.sqlite" \
            --native-receipt "$receipt" --output "$root/run" --execute --deadline-epoch "$deadline" \
            "${storage[@]}"
        python -m scripts.llama_pair_aspd.check --config "$config" --run-dir "$root/run" \
            --sparse-updates 12208 --output "$root/terminal-receipt.json"
        ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
