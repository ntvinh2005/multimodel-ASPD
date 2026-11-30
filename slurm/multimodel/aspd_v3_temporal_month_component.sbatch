#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-month-component
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:22:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail

cd "${REPO:?Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected experiment commit}"
test "$(cat "${PREPARED:?sealed month task preparation}/COMPLETE")" = "${PREPARATION_SHA:?task seal}"
test "$(cat "${BACKGROUND:?sealed natural background pools}/COMPLETE")" = "${BACKGROUND_SHA:?background seal}"
test -z "$(git status --short --untracked-files=no)"
test ! -e "${OUTPUT:?new result directory}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ ${STAGE:-discovery} == heldout ]]; then
    extra+=(--plan "${PLAN:?sealed discovery}" --scope "${SCOPE:-full}")
elif [[ -n ${RESTORATION_FROM:-} ]]; then
    extra+=(--restoration-from "$RESTORATION_FROM")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.trace_month_component run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$PREPARED" --background "$BACKGROUND" --output "$OUTPUT" \
  --split "${STAGE:-discovery}" "${extra[@]}"
