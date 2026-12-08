#!/usr/bin/env bash
#SBATCH --job-name=aspd-b1-100m-intruder
#SBATCH --account=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --time=01:15:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-b1-100m-intruder-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/aspd-b1-100m-intruder-%j.err

set -euo pipefail
ulimit -c 0

ROOT=/blue/thai/share/multimodel-ASPD
PYTHON="${ROOT}/repo/.venv/bin/python"
VLLM="${ROOT}/envs/vllm-paper-0.11.0/bin/vllm"
RUN="${ROOT}/work/out/multimodel/aspd_v3/layer-masking-b-v1/main/B1"
CHECKPOINT="${RUN}/weights/step-000012208"
RESULT_ROOT="${ROOT}/work/out/multimodel/aspd_v3/layer-masking-b-v1/intruder"
OUTPUT="${RESULT_ROOT}/job_${SLURM_JOB_ID}"
EXTRACTION="${OUTPUT}/extraction"
HARVEST="${EXTRACTION}/harvest/h-step012208"
RESUME_JOB=${2:-}
if [[ -n "${RESUME_JOB}" ]]; then
    [[ "${RESUME_JOB}" =~ ^[0-9]+$ && "${RESUME_JOB}" != "${SLURM_JOB_ID}" ]]
    EXTRACTION="${RESULT_ROOT}/job_${RESUME_JOB}/extraction"
    HARVEST="${OUTPUT}/resumed_harvest"
fi
HISTORICAL=/blue/thai/vinhnguyen1/aspd_v3/evaluation/paper_intruder_step13000_v1
CONFIG=configs/multimodel/aspd_v3/main500m_preparation_v1.yaml
PROTOCOL=configs/multimodel/aspd_v3/layer_masking_b1_100m_paper_intruder_v1.yaml
REFERENCE=configs/multimodel/aspd_v3/main500m_step13000_paper_intruder_v1.yaml

cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment B worktree}"
if [[ "$(git rev-parse HEAD)" != "${1:?Pass the reviewed commit}" || -n "$(git status --porcelain)" ]]; then
    echo "Commit mismatch or dirty evaluation worktree" >&2
    exit 2
fi
module load conda
source "${ROOT}/env.sh"
export PYTHONPATH=$PWD
export HF_HOME="${ROOT}/cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:?Slurm node-local temporary directory is required}"
export VLLM_CACHE_ROOT="${TMPDIR}/vllm-cache"
export TRITON_CACHE_DIR="${TMPDIR}/triton-cache"

MODEL=unsloth/Llama-3.3-70B-Instruct
SNAPSHOT="${HF_HOME}/hub/models--unsloth--Llama-3.3-70B-Instruct/snapshots/99cd0d2c829e92a67c844f9144c2509632e5c87f"
TOKENIZER="${HF_HOME}/hub/models--google--gemma-2-2b-it/snapshots/299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
test -x "${VLLM}"
test -s "${SNAPSHOT}/model.safetensors.index.json"
test -s "${TOKENIZER}/tokenizer.json"
test -s "${CHECKPOINT}/COMPLETE"
test -s "${RUN}/FINAL_WEIGHTS.json"
test ! -e "${OUTPUT}"
"${PYTHON}" - "${CONFIG}" <<'PY'
from pathlib import Path
import sys

from aspd.multimodel.v3.layer_masking import LayerMaskingRun

run = LayerMaskingRun.load(Path("configs/multimodel/aspd_v3/layer_masking_b_v1.yaml"),
                           Path(sys.argv[1]), "B1")
used = run.project_usage_bytes()
reserve = 16 * 1024**3
if used + reserve > run.storage_ceiling:
    raise SystemExit(f"Interpretability storage blocked: {used} + {reserve} B")
print(f"Interpretability storage admitted: {used} B used, {reserve} B reserved.")
PY

COMPARISON=(
    -m aspd.multimodel.cli.compare_aspd_v31_b1_paper_intruder
    --reference-protocol "${REFERENCE}" --protocol "${PROTOCOL}"
    --reference-extraction "${HISTORICAL}/extraction/job_50776182"
    --reference-judge "${HISTORICAL}/judge/job_50781133/results"
)
"${PYTHON}" "${COMPARISON[@]}"
if [[ -z "${RESUME_JOB}" ]]; then
    "${PYTHON}" -m aspd.multimodel.cli.extract_aspd_v3_paper_intruder_colocated \
        --config "${CONFIG}" --protocol "${PROTOCOL}" --checkpoint "${CHECKPOINT}" \
        --source-run-manifest "${RUN}/run_manifest.json" --output-dir "${EXTRACTION}" --local-files-only
    "${PYTHON}" "${COMPARISON[@]}" --extraction "${EXTRACTION}"
    "${PYTHON}" -m aspd.multimodel.cli.prepare_aspd_v3_paper_intruder \
        --protocol "${PROTOCOL}" --extraction-dir "${EXTRACTION}" --harvest-dir "${HARVEST}"
else
    "${PYTHON}" "${COMPARISON[@]}" --extraction "${EXTRACTION}"
    source_harvest="${EXTRACTION}/harvest/h-step012208"
    for artifact in PREPARED harvest_meta.json harvest.db; do
        test -s "${source_harvest}/${artifact}"
    done
    test ! -e "${source_harvest}/harvest.db-wal"
    test ! -e "${source_harvest}/harvest.db-journal"
    mkdir -p "${HARVEST}"
    printf '%s\n' "${RESUME_JOB}" >"${OUTPUT}/resume_source_job.txt"
    sha256sum "${source_harvest}/harvest.db" >"${OUTPUT}/resume_source_db.sha256"
    cp -- "${source_harvest}/PREPARED" "${source_harvest}/harvest_meta.json" \
        "${source_harvest}/harvest.db" "${HARVEST}/"
    cmp "${source_harvest}/harvest.db" "${HARVEST}/harvest.db"
fi

PORT=8010
"${VLLM}" serve "${SNAPSHOT}" --served-model-name "${MODEL}" --host 127.0.0.1 --port "${PORT}" \
    --max-model-len 16384 --gpu-memory-utilization 0.92 >"${OUTPUT}/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill "${VLLM_PID}" 2>/dev/null || true' EXIT
ready=0
for _attempt in $(seq 1 120); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >"${OUTPUT}/served_models.json"; then
        ready=1
        break
    fi
    kill -0 "${VLLM_PID}" 2>/dev/null || exit 3
    sleep 5
done
test "${ready}" -eq 1

"${PYTHON}" -m aspd.multimodel.cli.judge_aspd_v3_paper_intruder \
    --protocol "${PROTOCOL}" --extraction-dir "${EXTRACTION}" --harvest-dir "${HARVEST}" \
    --tokenizer "${TOKENIZER}" --judge-base-url "http://127.0.0.1:${PORT}/v1" \
    --judge-concurrency 64 --output-dir "${OUTPUT}/judge"
"${PYTHON}" "${COMPARISON[@]}" --extraction "${EXTRACTION}" --judge "${OUTPUT}/judge" \
    --output "${OUTPUT}/comparison.json"
