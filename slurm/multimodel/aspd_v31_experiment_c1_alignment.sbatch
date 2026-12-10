#!/usr/bin/env bash
#SBATCH --job-name=aspd-c1-align
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c1-align-%j.out
set -euo pipefail

test "$#" -eq 1
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment C.1 worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
out="${root}/work/out/multimodel/aspd_v3/experiment-c1-matched/evidence/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.experiment_c1_matched_sources \
    --config configs/multimodel/aspd_v3/experiment_c1_matched_sources.yaml \
    align --git-sha "$1" --output "${out}/alignment.json"
