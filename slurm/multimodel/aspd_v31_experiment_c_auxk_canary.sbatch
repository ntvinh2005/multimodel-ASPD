#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-auxk-canary
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-auxk-canary-%j.out
set -euo pipefail

test "$#" -eq 1
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/engineering/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.benchmark_experiment_c_auxk \
    --device cuda --anchors 2048 --features 8192 --width 2048 --dead 2715 --iterations 3 \
    --output "${out}/auxk_backends.json"
