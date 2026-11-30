#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-native-preparation
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:14:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected experiment commit}"
test "$(cat "${PREPARED:?sealed month preparation}/COMPLETE")" = "${PREPARATION_SHA:?task seal}"
test -z "$(git status --short --untracked-files=no)"
test ! -e "${OUTPUT:?new result directory}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
case "${MODEL:?granite, smol or both}" in
    both) models=(smol granite) ;;
    smol|granite) models=("$MODEL") ;;
    *) printf 'Unknown B native model %s\n' "$MODEL" >&2; exit 2 ;;
esac
if [[ $MODEL == both ]]; then
    mkdir "$OUTPUT"
fi
for model in "${models[@]}"; do
    extra=()
    fold="$OUTPUT"
    plan="${PLAN:-}"
    if [[ $MODEL == both ]]; then
        fold="$OUTPUT/$model"
        plan="${plan:+$plan/$model}"
    fi
    if [[ ${STAGE:-discovery} == heldout ]]; then
        extra+=(--plan "${plan:?sealed discovery}" --scope "${SCOPE:-full}")
    fi
    /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.trace_native_month_preparation \
      --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
      --prepared "$PREPARED" --output "$fold" --model "$model" \
      --split "${STAGE:-discovery}" "${extra[@]}"
done
