#!/usr/bin/env bash
#SBATCH --job-name=aspd-deep-temporal-localize
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=00:20:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err

set -euo pipefail
cd "${REPO:?isolated experiment worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned source commit}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed preparation}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
test "$(cat "${SCREEN:?sealed screen}/COMPLETE")" = "${SCREEN_SHA:?expected screen hash}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.localize_deep_temporal \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --screen "$SCREEN" --model "${MODEL:?one frozen model}" --output "${OUTPUT:?fresh artifact directory}" \
  --form "${FORM:?qualified primary form}" --operation "${OPERATION:?qualified operation}"
