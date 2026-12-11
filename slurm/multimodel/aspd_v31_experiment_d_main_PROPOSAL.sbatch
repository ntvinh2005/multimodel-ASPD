#!/usr/bin/env bash
#SBATCH --job-name=aspd-d-main
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-d-main-%j.out
set -euo pipefail

# Request the reviewed account and wall time in a separate submission.
test "$#" -eq 6
reviewed_sha="$1"
config="$(realpath -e -- "$2")"
steps="$3"
evidence="$(realpath -e -- "$4")"
authorization="$(realpath -e -- "$5")"
predecessor="$(realpath -e -- "$6")"
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment D worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
test -n "${SLURM_JOB_ID:?This template requires an existing Slurm allocation}"

root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
base="${root}/work/out/multimodel/aspd_v3/experiment-d/training/job_${SLURM_JOB_ID}"
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
    -m aspd.multimodel.cli.train_aspd_v3_2b --config "${config}" --strategy model_owned \
    --mode main --max-steps "${steps}" --run-dir "${base}" --resume-checkpoint "${predecessor}" \
    --experiment-c-evidence "${evidence}" --experiment-c-authorization "${authorization}"
