#!/bin/bash
#SBATCH --job-name=toy-complete-functional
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
# Fail closed if another allocation appeared between submission and job startup.
OTHER_GPU=$(squeue -u "$USER" --states=RUNNING,COMPLETING -h -o '%A|%b' | awk -F '|' -v own="$SLURM_JOB_ID" '$1 != own && $2 ~ /gpu/')
if test -n "$OTHER_GPU"; then
  echo "BLOCKED: another GPU allocation is active: $OTHER_GPU"
  exit 78
fi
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
 --checkpoint-sha256 91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a
 --candidates "$BASE/artifacts/phase2_groups_v1/discovery/candidates.json"
 --candidates-sha256 c4841a93e3e4c92357584126cc46b21f246158a00c466ee490709c3518a0cf26 --device cuda)
"$PY" -m experiments.toy_completion_v1.screen "${COMMON[@]}" \
 --group-results "$BASE/artifacts/phase2_groups_v1/validation_groups/group_effects.json" --out "$TOY_OUTPUT_ROOT/screen"
ROOT_SHA=$(sha256sum "$TOY_OUTPUT_ROOT/screen/roots.json")
ROOT_SHA=${ROOT_SHA%% *}
chmod a-w "$TOY_OUTPUT_ROOT/screen/roots.json"
"$PY" -m experiments.toy_completion_v1.circuits "${COMMON[@]}" --stage validation --per-context 128 \
 --group-results "$BASE/artifacts/phase2_groups_v1/validation_groups/group_effects.json" \
 --root-manifest "$TOY_OUTPUT_ROOT/screen/roots.json" --root-manifest-sha256 "$ROOT_SHA" \
 --out "$TOY_OUTPUT_ROOT/validation_paths"
GRAPH_SHA=$(sha256sum "$TOY_OUTPUT_ROOT/validation_paths/graphs.json")
GRAPH_SHA=${GRAPH_SHA%% *}
chmod a-w "$TOY_OUTPUT_ROOT/validation_paths/graphs.json"
"$PY" -m experiments.toy_completion_v1.circuits "${COMMON[@]}" --stage confirmation --per-context 128 \
 --graphs "$TOY_OUTPUT_ROOT/validation_paths/graphs.json" --graphs-sha256 "$GRAPH_SHA" --confirmation-seed 2026122905 \
 --exclude-inputs "$TOY_CODE_ROOT/experiments/toy_completion_v1/results/phase1_refit/fresh_functional_confirmation/inputs.json" \
 --exclude-inputs "$BASE/artifacts/phase2_paths_v1/confirmation_paths/input_cases.json" \
 --exclude-inputs "$BASE/artifacts/q1_frozen_v2/confirmation/inputs.json" \
 --out "$TOY_OUTPUT_ROOT/confirmation_paths"
