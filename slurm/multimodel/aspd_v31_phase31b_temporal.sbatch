#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase31b
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated worktree required}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned source revision required}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed cohort required}/COMPLETE")" = "${PREP_SHA:?preparation hash required}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ -n "${FAMILY_LIMIT:-}" ]]; then extra+=(--limit-families "$FAMILY_LIMIT"); fi
if [[ -n "${FREEZE:-}" ]]; then extra+=(--freeze "$FREEZE"); fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.evaluate_phase31b_temporal screen \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --model "${MODEL:?frozen model required}" --output "${OUTPUT:?fresh output required}" "${extra[@]}"
