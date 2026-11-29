#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-b-month-path
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:16:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected base revision}"
for part in validate_temporal_month_aspd_path summarize_temporal_month; do
    test "$(sha256sum "aspd/multimodel/cli/$part.py" | cut -d' ' -f1)" = "${!part:?expected source hash}"
done
test "$(sha256sum aspd/multimodel/v3/temporal_aspd_receiver_paths.py | cut -d' ' -f1)" = "${HELPER_SHA:?path adapter hash}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.validate_temporal_month_aspd_path \
    --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
    --discovery "${DISCOVERY:?frozen discovery cohort}" --confirmation "${CONFIRMATION:?measured confirmation}" \
    --native "${NATIVE:?sealed confirmation native prefix}" --output "${OUTPUT:?new path result directory}"
