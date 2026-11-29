#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-month
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --array=0-2%2
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?Experiment B worktree}"
models=(gemma smol granite)
model="${models[${SLURM_ARRAY_TASK_ID:?model array index}]}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected source revision}"
test "$(sha256sum aspd/multimodel/cli/trace_temporal_month.py | cut -d' ' -f1)" = "${DRIVER_SHA:?driver hash}"
test "$(sha256sum aspd/multimodel/v3/temporal_attention_edges.py | cut -d' ' -f1)" = "${EDGE_SHA:?edge helper hash}"
test "$(cat "${PREPARED:?sealed B preparation}/COMPLETE")" = "${PREPARATION_SHA:?data seal}"
path="${OUTPUT:?new result prefix}-$model"
test ! -e "$path"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ ${STAGE:-discovery} == heldout ]]; then
    extra+=(--plan "${PLAN_PREFIX:?frozen discovery prefix}-$model")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.trace_temporal_month \
    --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
    --output "$path" --model "$model" --split "${STAGE:-discovery}" "${extra[@]}"
