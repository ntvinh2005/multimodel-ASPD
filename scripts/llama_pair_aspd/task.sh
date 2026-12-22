#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "$#" -lt 5 ]]; then
    printf '%s\n' 'Usage: task.sh {corpus|train} CONFIG AUDIT_DIR MODEL_ROOT EXCLUSIONS --storage-root PATH [...]'
    [[ "${1:-}" == --help ]]
    exit
fi
phase=$1
config=$2
root=$3
models=$4
exclusions=$5
shift 5
storage=("$@")
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
python -m aspd.multimodel.llama_four check-protocol --config "$config" \
    --expected llama_base_finance_two_owner_exploratory10m

case "$phase" in
    corpus)
        export CUDA_VISIBLE_DEVICES=
        python -m scripts.prepare_pair_wikitext --parquet "$root/wikitext.parquet" \
            --exclusions "$exclusions" --output "$root/articles.jsonl" > "$root/source-extraction.json"
        python -m aspd.multimodel.llama_four prepare --config "$config" --model-root "$models" \
            --input "$root/articles.jsonl" --exclusions "$exclusions" --output "$root/aligned.sqlite" \
            --max-database-bytes 3221225472 "${storage[@]}"
        python -m aspd.multimodel.llama_four estimate --config "$config" --snapshot \
            --run-dir "$root/run" "${storage[@]}" > "$root/training-storage.json"
        python -m aspd.multimodel.llama_four.corpus_audit qualify --config "$config" \
            --corpus "$root/aligned.sqlite" --output "$root/corpus-capacity.json"
        ;;
    train)
        deadline=${ASPD_JOB_DEADLINE_EPOCH:-${SLURM_JOB_END_TIME:-}}
        if [[ -z "$deadline" && -n "${SLURM_JOB_ID:-}" ]]; then
            details="$(scontrol show job "$SLURM_JOB_ID" --oneliner)"
            [[ "$details" =~ EndTime=([^[:space:]]+) ]]
            deadline="$(date -d "${BASH_REMATCH[1]}" +%s)"
        fi
        [[ "$deadline" =~ ^[0-9]+$ ]]
        test -s "$root/training-storage.json"
        python - "$root" <<'PY'
import json
import sys
from pathlib import Path

from aspd.multimodel.llama_four.settings import digest

root = Path(sys.argv[1])
record = json.loads((root / "corpus-capacity.json").read_text())
if record["status"] != "CAPACITY_PASS" or record["manifest_sha256"] != digest(root / "aligned.json"):
    raise SystemExit("The prepared corpus does not have a matching capacity receipt")
PY
        python -m aspd.multimodel.llama_four verify-models --config "$config" \
            --model-root "$models" --device cuda:0 --output "$root/native.json" --execute
        common=(--config "$config" --model-root "$models" --corpus "$root/aligned.sqlite"
                --native-receipt "$root/native.json" --output "$root/run" --execute
                --deadline-epoch "$deadline" "${storage[@]}")
        launch() {
            torchrun --standalone --nproc-per-node=2 -m aspd.multimodel.llama_four "$@"
        }
        launch train "${common[@]}" --stage-a-only
        launch calibrate "${common[@]}"
        launch train "${common[@]}" --stop-at-sparse-update 4
        python -m scripts.llama_pair_aspd.check --config "$config" --run-dir "$root/run" \
            --sparse-updates 4 --output "$root/early-sparse-receipt.json"
        launch train "${common[@]}" --snapshot
        python -m scripts.llama_pair_aspd.check --config "$config" --run-dir "$root/run" \
            --sparse-updates 1221 --output "$root/terminal-receipt.json"
        ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
