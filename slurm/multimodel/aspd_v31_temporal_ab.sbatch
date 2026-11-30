#!/usr/bin/env bash
#SBATCH --job-name=aspd-ab-integration
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?AB worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?AB source commit}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed AB cohort}/COMPLETE")" = "${PREPARATION_SHA:?AB cohort hash}"
test "$(cat "${BACKGROUND:?sealed background}/COMPLETE")" = "${BACKGROUND_SHA:?background hash}"
test ! -e "${OUTPUT:?fresh output path}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ ${STAGE:-discovery} == heldout ]]; then
    test "$(cat "${FREEZE:?sealed AB discovery freeze}/COMPLETE")" = "${FREEZE_SHA:?AB freeze hash}"
    extra+=(--freeze "$FREEZE")
fi
exec ../../.venv/bin/python -u -m aspd.multimodel.cli.trace_temporal_ab run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$PREPARED" --background "$BACKGROUND" --output "$OUTPUT" "${extra[@]}"
