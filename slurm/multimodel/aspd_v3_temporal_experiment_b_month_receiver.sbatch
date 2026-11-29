#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-month-receiver
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:12:00
#SBATCH --array=0-5%1
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected source revision}"
test "$(sha256sum aspd/multimodel/cli/validate_temporal_month_receiver.py | cut -d' ' -f1)" = "${REPLAY_SHA:?replay driver hash}"
test "$(sha256sum aspd/multimodel/v3/temporal_receiver_paths.py | cut -d' ' -f1)" = "${REPLAY_HELPER_SHA:?replay adapter hash}"
models=(gemma smol granite)
index="${SLURM_ARRAY_TASK_ID:?model and split index}"
model="${models[$((index % 3))]}"
split=discovery
if ((index >= 3)); then
    split=confirmation
fi
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.validate_temporal_month_receiver \
    --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
    --native "${NATIVE:?native pilot root prefix}-$split-$model" \
    --output "${OUTPUT:?new receiver result prefix}-$split-$model"
