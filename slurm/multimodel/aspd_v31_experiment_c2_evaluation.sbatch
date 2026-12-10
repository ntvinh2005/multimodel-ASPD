#!/usr/bin/env bash
#SBATCH --job-name=aspd-c2-heldout
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c2-heldout-%j.out
set -euo pipefail

test "$#" -eq 3
endpoint="$(realpath -e "$2")"
alignment="$(realpath -e "$3")"
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment C.2 worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out="${root}/work/out/multimodel/aspd_v3/experiment-c2-rmsnorm/evaluation/job_${SLURM_JOB_ID}"
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
    -m aspd.multimodel.cli.evaluate_experiment_c2 \
    --config configs/multimodel/aspd_v3/experiment_c2_rmsnorm_capture.yaml \
    --endpoint-report "${endpoint}" --alignment "${alignment}" --output "${out}"
