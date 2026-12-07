#!/usr/bin/env bash
# Run one arm and one phase per job. Requires a separate explicit submission.
#SBATCH --job-name=aspd-v31-layer-masking
#SBATCH --account=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@2700
#SBATCH --open-mode=append
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-v31-layer-masking-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/aspd-v31-layer-masking-%j.err
set -euo pipefail

HISTORICAL_BASELINE=""
case "${1:-} ${2:-}" in
  "preflight B0"|"preflight B1") PHASE=preflight; ARM=$2; STEPS=4 ;;
  "main B0"|"main B1") PHASE=main; ARM=$2; STEPS=12208 ;;
  "main-historical B1")
    PHASE=main
    ARM=B1
    STEPS=12208
    HISTORICAL_BASELINE=docs/multimodel/results/aspd_v31_layer_masking_b_assets/historical_b0_100m_diagnostic.json
    ;;
  *) echo "Supply preflight or main with an arm, or main-historical B1, and the reviewed commit." >&2; exit 2 ;;
esac
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment B worktree}"
if [[ "$(git rev-parse HEAD)" != "${3:?Pass the reviewed commit}" || -n "$(git status --porcelain)" ]]; then
  echo "Commit mismatch or dirty Experiment B worktree." >&2
  exit 2
fi

module load conda
source /blue/thai/share/multimodel-ASPD/env.sh
export PYTHONPATH=$PWD
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1
PYTHON=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
TORCHRUN=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/torchrun
BASE_CONFIG=configs/multimodel/aspd_v3/main500m_preparation_v1.yaml
MASKING_CONFIG=configs/multimodel/aspd_v3/layer_masking_b_v1.yaml
AUDIT_DIR=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/aspd-layer-masking.XXXXXX")
AUDIT_PATH="${AUDIT_DIR}/storage.json"
STORAGE_ARGS=()
HISTORICAL_TRAINER_ARGS=()
HISTORICAL_RECORD_ARGS=()
if [[ -n "${HISTORICAL_BASELINE}" ]]; then
  HISTORICAL_TRAINER_ARGS=(--layer-masking-historical-baseline "${HISTORICAL_BASELINE}")
  HISTORICAL_RECORD_ARGS=(--historical-baseline "${HISTORICAL_BASELINE}")
fi
if [[ "${PHASE}" == main ]]; then
  STORAGE_ARGS=(--lean-production)
fi
"${PYTHON}" -m aspd.multimodel.cli.audit_aspd_layer_masking_b \
  --config "${MASKING_CONFIG}" --base-config "${BASE_CONFIG}" \
  --arm "${ARM}" --phase "${PHASE}" --output "${AUDIT_PATH}" "${STORAGE_ARGS[@]}" "${HISTORICAL_RECORD_ARGS[@]}"
RUN_DIR=$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_dir"])' "${AUDIT_PATH}")

CONTINUATION_ARGS=()
if [[ -n "${4:-}" ]]; then
  CONTINUATION_ARGS=(--continuation-authorization "$4")
fi
if [[ "${PHASE}" == preflight ]]; then
  exec "${TORCHRUN}" --standalone --nnodes=1 --nproc-per-node=3 \
    -m aspd.multimodel.cli.train_aspd_v3_2b --mode "${PHASE}" --strategy model_owned \
    --config "${BASE_CONFIG}" --run-dir "${RUN_DIR}" --max-steps "${STEPS}" --warmup-steps 0 \
    --local-files-only --profile-stages --layer-masking-config "${MASKING_CONFIG}" \
    --layer-masking-arm "${ARM}" --layer-masking-storage-report "${AUDIT_PATH}" \
    "${CONTINUATION_ARGS[@]}"
fi

export ASPD_STOP_REQUEST_FILE="${RUN_DIR}/.slurm-stop-request-${SLURM_JOB_ID}"
export ASPD_SIGNAL_COMPLETION_ARTIFACT="${RUN_DIR}/signal_checkpoint_complete-${SLURM_JOB_ID}.json"
request_checkpoint_stop() {
  if [[ -d "${RUN_DIR}" ]]; then
    touch "${ASPD_STOP_REQUEST_FILE}"
  fi
}
trap request_checkpoint_stop USR1
setsid "${TORCHRUN}" --standalone --nnodes=1 --nproc-per-node=3 \
  -m aspd.multimodel.cli.train_aspd_v3_2b --mode "${PHASE}" --strategy model_owned \
  --config "${BASE_CONFIG}" --run-dir "${RUN_DIR}" --max-steps "${STEPS}" --warmup-steps 0 \
  --local-files-only --layer-masking-config "${MASKING_CONFIG}" --layer-masking-arm "${ARM}" \
  --layer-masking-storage-report "${AUDIT_PATH}" --layer-masking-lean-production \
  "${HISTORICAL_TRAINER_ARGS[@]}" "${CONTINUATION_ARGS[@]}" &
TRAINER_PID=$!
while true; do
  TRAINER_RC=0
  wait "${TRAINER_PID}" || TRAINER_RC=$?
  if ! kill -0 "${TRAINER_PID}" 2>/dev/null; then
    break
  fi
done
if [[ "${TRAINER_RC}" -ne 0 ]]; then
  exit "${TRAINER_RC}"
fi
# B1 uses afterok. A signal-only checkpoint must not release the dependent arm.
"${PYTHON}" -m aspd.multimodel.cli.finalize_aspd_layer_masking_b \
  --config "${MASKING_CONFIG}" --base-config "${BASE_CONFIG}" --arm "${ARM}" \
  --source-git-sha "$3" "${HISTORICAL_RECORD_ARGS[@]}"
