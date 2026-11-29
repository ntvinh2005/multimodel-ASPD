#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-month-aspd
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected base revision}"
test "$(cat "${PREPARED:?sealed Experiment B data}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
test "$(sha256sum aspd/multimodel/cli/measure_temporal_month_aspd.py | cut -d' ' -f1)" = "${ASPD_SHA:?driver hash}"
test "$(sha256sum aspd/multimodel/v3/temporal_value_receivers.py | cut -d' ' -f1)" = "${RECEIVER_SHA:?receiver intervention hash}"
test "$(sha256sum aspd/multimodel/cli/trace_temporal_month.py | cut -d' ' -f1)" = "${DRIVER_SHA:?native driver hash}"
test "$(sha256sum aspd/multimodel/v3/temporal_attention_edges.py | cut -d' ' -f1)" = "${EDGE_SHA:?native attention hash}"
# Only the pinned validation background needs streaming access.
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ ${STAGE:-discovery} == heldout ]]; then
    extra+=(--cohort "${COHORT:?frozen discovery cohort}")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_temporal_month_aspd \
    --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
    --output "${OUTPUT:?new result path}" --native "${NATIVE:?native split result prefix}" \
    --split "${STAGE:-discovery}" "${extra[@]}"
