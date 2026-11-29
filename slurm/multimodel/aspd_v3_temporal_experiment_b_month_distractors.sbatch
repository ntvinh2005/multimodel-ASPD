#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-month-distractor
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:08:00
#SBATCH --array=0-2%1
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected source revision}"
test "$(sha256sum aspd/multimodel/cli/probe_temporal_month_distractors.py | cut -d' ' -f1)" = "${DISTRACTOR_SHA:?probe driver hash}"
models=(gemma smol granite)
model="${models[${SLURM_ARRAY_TASK_ID:?model index}]}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.probe_temporal_month_distractors \
    --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
    --prepared "${PREPARED:?sealed B preparation}" \
    --plan "${PLAN_PREFIX:?frozen discovery prefix}-$model" \
    --output "${OUTPUT:?new distractor result prefix}-$model"
