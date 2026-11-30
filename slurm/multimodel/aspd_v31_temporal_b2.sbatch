#!/usr/bin/env bash
#SBATCH --job-name=aspd-b2-specialization
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?B2 worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?B2 source commit}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed B2 cohort}/COMPLETE")" = "${PREPARATION_SHA:?B2 cohort hash}"
test "$(cat "${BACKGROUND:?sealed natural background}/COMPLETE")" = "${BACKGROUND_SHA:?natural background hash}"
test ! -e "${OUTPUT:?fresh output path}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec ../../.venv/bin/python -u -m aspd.multimodel.cli.profile_temporal_b2 run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$PREPARED" --background "$BACKGROUND" --output "$OUTPUT" --causal \
  --split "${SPLIT:-discovery}"
