#!/usr/bin/env bash
#SBATCH --job-name=aspd-temporal-b
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:45:00
#SBATCH --array=0-2%3
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated Experiment B worktree}"
models=(gemma smol granite)
model="${models[${SLURM_ARRAY_TASK_ID:?one array task per model}]}"
pilot="${PILOT:?completed pilot prefix}-$model"
output="${OUTPUT:?new full-run prefix}-$model"
test "$(git rev-parse HEAD)" = "${REVISION:?expected base revision}"
test "$(sha256sum aspd/multimodel/cli/evaluate_temporal_format.py | cut -d' ' -f1)" = "${DRIVER_SHA:?expected driver hash}"
test "$(sha256sum aspd/multimodel/v3/temporal_format.py | cut -d' ' -f1)" = "${DESIGN_SHA:?expected design hash}"
test "$(cat "${PREPARED:?sealed Experiment B data}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
for arm in measure patch; do
  test "$(sha256sum "$pilot-$arm/manifest.json" | cut -d' ' -f1)" = "$(cat "$pilot-$arm/COMPLETE")"
done
for arm in discovery patch-discovery confirmation patch-confirmation; do
  test ! -e "$output-$arm"
done
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
driver=( "$python" -u -m aspd.multimodel.cli.evaluate_temporal_format )
args=( --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" --models "$model" )
"${driver[@]}" measure "${args[@]}" --split discovery --output "$output-discovery"
"${driver[@]}" patch "${args[@]}" --split discovery --plan "$output-discovery" --output "$output-patch-discovery"
"${driver[@]}" measure "${args[@]}" --split heldout --plan "$output-discovery" --output "$output-confirmation"
"${driver[@]}" patch "${args[@]}" --split heldout --plan "$output-discovery" --output "$output-patch-confirmation"
