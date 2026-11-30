#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-convergence-answers
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=00:12:00
#SBATCH --array=0-2%2
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?Experiment B worktree}"
models=(gemma smol granite)
model="${models[${SLURM_ARRAY_TASK_ID:?model array index}]}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected base}"
test "$(sha256sum aspd/multimodel/cli/validate_temporal_convergence_answers.py | cut -d' ' -f1)" = "${ANSWER_SHA:?driver hash}"
test "$(cat "${PREPARED:?sealed preparation}/COMPLETE")" = "${PREPARATION_SHA:?preparation seal}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.validate_temporal_convergence_answers \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --confirmation "${NATIVE:?sealed native confirmation prefix}-$model" --output "${OUTPUT:?new output prefix}-$model"
