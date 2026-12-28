#!/bin/bash
#SBATCH --job-name=toy-complete-paths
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
BASE=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
REFIT="$BASE/artifacts/phase1_refit_v1/refit/state.pt"
REFIT_SHA=91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a
CANDIDATES="$BASE/artifacts/phase2_groups_v1/discovery/candidates.json"
CANDIDATE_SHA=c4841a93e3e4c92357584126cc46b21f246158a00c466ee490709c3518a0cf26
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TOY_CODE_ROOT"
cd "$TOY_CODE_ROOT"
git rev-parse HEAD
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
COMMON=(--archive-root "$ARCHIVE" --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code"
 --checkpoint "$REFIT" --checkpoint-sha256 "$REFIT_SHA"
 --candidates "$CANDIDATES" --candidates-sha256 "$CANDIDATE_SHA" --device cuda --per-context 128)
"$PY" -m experiments.toy_completion_v1.circuits "${COMMON[@]}" --stage validation \
 --group-results "$BASE/artifacts/phase2_groups_v1/validation_groups/group_effects.json" \
 --out "$TOY_OUTPUT_ROOT/validation_paths"
GRAPH_SHA=$(sha256sum "$TOY_OUTPUT_ROOT/validation_paths/graphs.json")
GRAPH_SHA=${GRAPH_SHA%% *}
chmod a-w "$TOY_OUTPUT_ROOT/validation_paths/graphs.json"
# The graph is sealed before any fresh confirmation endpoint is evaluated.
"$PY" -m experiments.toy_completion_v1.circuits "${COMMON[@]}" --stage confirmation \
 --graphs "$TOY_OUTPUT_ROOT/validation_paths/graphs.json" --graphs-sha256 "$GRAPH_SHA" \
 --exclude-inputs "$TOY_CODE_ROOT/experiments/toy_completion_v1/results/phase1_refit/fresh_functional_confirmation/inputs.json" \
 --out "$TOY_OUTPUT_ROOT/confirmation_paths"
