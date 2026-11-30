#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-a-prefix
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated Experiment A source tree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected source revision}"
test "$(cat "${PREPARED:?sealed Experiment A data}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
test "$(cat "${MEASUREMENT:?sealed Experiment A joint gate results}/COMPLETE")" = "${MEASUREMENT_SHA:?expected measurement hash}"
sha256sum -c "${SOURCE_LOCK:?expected source checksums}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_temporal_context_attention \
    --config configs/multimodel/aspd_v3/temporal_experiment_a_context_roles.yaml \
    --prepared "$PREPARED" --measurement "$MEASUREMENT" --output "${OUTPUT:?new absolute result path}"
