#!/usr/bin/env bash
#SBATCH --job-name=aspd-t1-source-components
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:24:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err

set -euo pipefail
cd "${REPO:?isolated experiment worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned source commit}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed preparation}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_deep_temporal_components \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --output "${OUTPUT:?fresh artifact directory}"
