#!/bin/bash
#SBATCH --job-name=toy-complete-attr
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/logs/%x-%j.err
set -euo pipefail
: "${TOY_CODE_ROOT:?pin committed runtime}"
: "${TOY_EXPECTED_COMMIT:?pin source revision}"
: "${TOY_OUTPUT_ROOT:?fresh output namespace}"
test "$(git -C "$TOY_CODE_ROOT" rev-parse HEAD)" = "$TOY_EXPECTED_COMMIT"
test -z "$(git -C "$TOY_CODE_ROOT" status --porcelain --untracked-files=no)"
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
REFIT=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/artifacts/phase1_refit_v1/refit/state.pt
REFIT_SHA=91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TOY_CODE_ROOT"
cd "$TOY_CODE_ROOT"
mkdir -p "$TOY_OUTPUT_ROOT"
git rev-parse HEAD
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
# This process never reads the model-membership reference table.
"$PY" -m experiments.toy_completion_v1.discover \
  --archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --out "$TOY_OUTPUT_ROOT/discovery" --device cuda
CANDIDATE_SHA=$(sha256sum "$TOY_OUTPUT_ROOT/discovery/candidates.json")
CANDIDATE_SHA=${CANDIDATE_SHA%% *}
"$PY" -m experiments.toy_completion_v1.attribute \
  --archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --checkpoint "$REFIT" --checkpoint-sha256 "$REFIT_SHA" \
  --candidates "$TOY_OUTPUT_ROOT/discovery/candidates.json" --candidates-sha256 "$CANDIDATE_SHA" \
  --out "$TOY_OUTPUT_ROOT/validation_groups" --split validation --seed 2026122804 \
  --per-digit 128 --device cuda
