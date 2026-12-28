#!/bin/bash
#SBATCH --job-name=toy-complete-diag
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
: "${TOY_CODE_ROOT:?pin an immutable committed worktree}"
: "${TOY_EXPECTED_COMMIT:?pin the executed source commit}"
: "${TOY_OUTPUT_ROOT:?use a fresh output namespace}"
test "$(git -C "$TOY_CODE_ROOT" rev-parse HEAD)" = "$TOY_EXPECTED_COMMIT"
test -z "$(git -C "$TOY_CODE_ROOT" status --porcelain --untracked-files=no)"
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TOY_CODE_ROOT"
cd "$TOY_CODE_ROOT"
mkdir -p "$TOY_OUTPUT_ROOT"
git rev-parse HEAD
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
"$PY" -m experiments.toy_completion_v1.diagnostics \
  --archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --run nat_h3b_outsite_C1024_K32_s0 --out "$TOY_OUTPUT_ROOT/validation_localization" \
  --split validation --seed 7771 --n-inputs 4096 --batch-size 128 --device cuda
"$PY" -m experiments.toy_completion_v1.diagnostics \
  --archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --run nat_h3b_outsite_C1024_K32_s0 --out "$TOY_OUTPUT_ROOT/historical_reproduction" \
  --split confirmation --seed 8881 --n-inputs 4096 --batch-size 128 --detailed-models '' --device cuda
