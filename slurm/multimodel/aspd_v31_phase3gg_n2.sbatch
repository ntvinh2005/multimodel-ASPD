#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase3gg-n2
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned code}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed independent cohort}/COMPLETE")" = "${PREP_SHA:?cohort seal}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
models=(gemma granite)
optional=()
if [[ "${COLOR_CONTROL:-0}" == 1 ]]; then
  models=(gemma smol granite)
  optional+=(--pairwise-color-control)
fi
for model in "${models[@]}"; do
  /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.evaluate_phase3n_temporal screen \
    --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
    --freeze "${FREEZE:?pairwise authorization}" --model "$model" --output "${OUTPUT:?output prefix}-$model" "${optional[@]}"
done
