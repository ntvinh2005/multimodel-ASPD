#!/bin/bash
#SBATCH --job-name=toy-controlled-replay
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
OTHER_GPU=$(squeue -u "$USER" --states=RUNNING,COMPLETING -h -o '%A|%b' | awk -F '|' -v own="$SLURM_JOB_ID" '$1 != own && $2 ~ /gpu/')
if test -n "$OTHER_GPU"; then echo "BLOCKED: $OTHER_GPU"; exit 78; fi
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
ARCHIVE=/blue/thai/share/multimodel-ASPD/repo/evaluations/minhdatle/toy_models
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TOY_CODE_ROOT"
cd "$TOY_CODE_ROOT"
git rev-parse HEAD
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
SHAS=(e6eb7d099823f43c7c350e3add473e843341ab6f7b540e2f55162380643e04a6
404e44566e782843e68d0293b41462f698ae6615758454e86a7bd859eba7d03a
455cae961b3afe38286e962ca270aa314fdc58c9212b03381048a9230951f836)
for SEED in 0 1 2; do
 CHECKPOINT="$ARCHIVE/runs/pop_v1/sched_staged_s$SEED/state.pt"
 "$PY" -m experiments.toy_completion_v1.discover --archive-root "$ARCHIVE" \
  --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" --checkpoint "$CHECKPOINT" \
  --out "$TOY_OUTPUT_ROOT/seed$SEED/discovery" --device cuda --per-digit 128 --seed 2026122803
 CANDIDATE_SHA=$(sha256sum "$TOY_OUTPUT_ROOT/seed$SEED/discovery/candidates.json")
 CANDIDATE_SHA=${CANDIDATE_SHA%% *}
 chmod a-w "$TOY_OUTPUT_ROOT/seed$SEED/discovery/candidates.json"
 "$PY" -m experiments.toy_completion_v1.attribute --archive-root "$ARCHIVE" \
  --code-root "$TOY_CODE_ROOT/evaluations/minhdatle/toy_models/code" \
  --checkpoint "$CHECKPOINT" --checkpoint-sha256 "${SHAS[$SEED]}" \
  --candidates "$TOY_OUTPUT_ROOT/seed$SEED/discovery/candidates.json" --candidates-sha256 "$CANDIDATE_SHA" \
  --out "$TOY_OUTPUT_ROOT/seed$SEED/confirmation_groups" --split confirmation --seed 2026122906 \
  --per-digit 128 --device cuda
done
