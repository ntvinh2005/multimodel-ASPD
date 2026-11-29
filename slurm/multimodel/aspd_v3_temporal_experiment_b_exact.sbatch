#!/usr/bin/env bash
#SBATCH --job-name=aspd-temporal-b-exact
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
test "$(sha256sum aspd/multimodel/cli/validate_temporal_format_edges.py | cut -d' ' -f1)" = "${VALIDATOR_SHA:?expected validator hash}"
test "$(sha256sum aspd/multimodel/v3/temporal_internal_edges.py | cut -d' ' -f1)" = "${EDGE_SHA:?expected adapter hash}"
test "$(cat "${PLAN:?sealed diagnostic boundary}/COMPLETE")" = "${PLAN_SHA:?expected boundary hash}"
test ! -e "${OUTPUT:?new exact replay location}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.validate_temporal_format_edges confirm \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "${PREPARED:?sealed Experiment B data}" --plan "$PLAN" \
  --confirmation "${CONFIRMATION:?sealed confirmation data}" --groups-per-field 20 --output "$OUTPUT"
