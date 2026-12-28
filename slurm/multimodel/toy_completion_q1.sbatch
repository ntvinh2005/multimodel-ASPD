#!/bin/bash
#SBATCH --job-name=toy-complete-q1
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/logs/%x-%j.err
set -euo pipefail
: "${TOY_CODE_ROOT:?pin committed runtime}"
: "${TOY_EXPECTED_COMMIT:?pin source revision}"
: "${TOY_OUTPUT_ROOT:?fresh output namespace}"
test "$(git -C "$TOY_CODE_ROOT" rev-parse HEAD)" = "$TOY_EXPECTED_COMMIT"
test -z "$(git -C "$TOY_CODE_ROOT" status --porcelain --untracked-files=no)"
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
BASE=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TOY_CODE_ROOT"
cd "$TOY_CODE_ROOT"
git rev-parse HEAD
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
COMMON=(--archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code"
 --checkpoint "$BASE/artifacts/phase1_refit_v1/refit/state.pt"
 --checkpoint-sha256 91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a --device cuda)
"$PY" -m experiments.toy_completion_v1.q1 "${COMMON[@]}" --stage discovery --n-inputs 4096 \
 --out "$TOY_OUTPUT_ROOT/discovery"
LABEL_SHA=$(sha256sum "$TOY_OUTPUT_ROOT/discovery/labels.json")
LABEL_SHA=${LABEL_SHA%% *}
chmod a-w "$TOY_OUTPUT_ROOT/discovery/labels.json"
"$PY" -m experiments.toy_completion_v1.q1 "${COMMON[@]}" --stage confirmation --n-inputs 2048 \
 --labels "$TOY_OUTPUT_ROOT/discovery/labels.json" --labels-sha256 "$LABEL_SHA" \
 --exclude-inputs "$TOY_CODE_ROOT/experiments/toy_completion_v1/results/phase1_refit/fresh_functional_confirmation/inputs.json" \
 --exclude-inputs "$BASE/artifacts/phase2_paths_v1/confirmation_paths/input_cases.json" \
 --out "$TOY_OUTPUT_ROOT/confirmation"
