#!/usr/bin/env bash
#SBATCH --job-name=aspd-deep-temporal-screen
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
test "$(git rev-parse HEAD)" = "${REVISION:?pinned code commit}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed preparation}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ -n "${FAMILY_LIMIT:-}" ]]; then
    extra+=(--limit-families "$FAMILY_LIMIT")
fi
if [[ ${SPLIT:-discovery} == heldout ]]; then
    extra+=(--freeze "${FREEZE:?lead-approved complete discovery lock}")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.evaluate_deep_temporal \
  screen --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --model "${MODEL:?one frozen model}" --split "${SPLIT:-discovery}" --output "${OUTPUT:?fresh artifact directory}" "${extra[@]}"
