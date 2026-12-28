#!/bin/bash
#SBATCH --job-name=toy-complete-refit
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
: "${TOY_CODE_ROOT:?pin a clean committed runtime}"
: "${TOY_EXPECTED_COMMIT:?pin source commit}"
: "${TOY_OUTPUT_ROOT:?use a fresh output directory}"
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
"$PY" -m experiments.toy_completion_v1.refit \
  --archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --out "$TOY_OUTPUT_ROOT/refit" --device cuda
CHECKPOINT_SHA=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$TOY_OUTPUT_ROOT/refit/refit.json")
# Fresh functional confirmation is not used for stopping or candidate discovery.
"$PY" -m experiments.toy_completion_v1.diagnostics \
  --archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --run nat_h3b_outsite_C1024_K32_s0 --checkpoint "$TOY_OUTPUT_ROOT/refit/state.pt" \
  --expected-sha256 "$CHECKPOINT_SHA" --out "$TOY_OUTPUT_ROOT/fresh_functional_confirmation" \
  --split confirmation --seed 2026122801 --n-inputs 4096 --batch-size 128 --detailed-models '' --device cuda
