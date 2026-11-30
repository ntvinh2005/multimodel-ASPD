#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-convergence-aspd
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
cd "${REPO:?Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected base}"
test "$(sha256sum aspd/multimodel/cli/measure_temporal_convergence_aspd.py | cut -d' ' -f1)" = "${ASPD_SHA:?driver hash}"
test "$(sha256sum aspd/multimodel/cli/evaluate_temporal_convergence.py | cut -d' ' -f1)" = "${DRIVER_SHA:?native driver hash}"
test "$(cat "${PREPARED:?new sealed preparation}/COMPLETE")" = "${PREPARATION_SHA:?data seal}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ ${STAGE:-discovery} == heldout ]]; then
    extra+=(--plan "${PLAN:?sealed component discovery}")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_temporal_convergence_aspd \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --previous "${PREVIOUS:?prior frozen month cohort}" --split "${STAGE:-discovery}" \
  "${extra[@]}" --output "${OUTPUT:?new result directory}"
