#!/usr/bin/env bash
#SBATCH --job-name=aspd-c2-capture
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c2-capture-%j.out
set -euo pipefail

case "${3:-pre}" in
  pre) config=experiment_c2_rmsnorm_capture.yaml ;;
  pre-mid) config=experiment_c2_premid_rmsnorm_capture.yaml ;;
  *) exit 64 ;;
esac
[[ "$#" -eq 2 || "$#" -eq 3 ]]
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment C.2 worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
out="${root}/work/out/multimodel/aspd_v3/experiment-c2-rmsnorm/evidence/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.experiment_c2 \
    --config "configs/multimodel/aspd_v3/${config}" preflight \
    --git-sha "$1" --alignment "$2" --output "${out}/boundary_preflight.json"
