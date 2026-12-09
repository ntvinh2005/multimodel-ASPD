#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-10m-validation
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-10m-validation-%j.out
set -euo pipefail

test "$#" -eq 3 || {
    test "$#" -eq 4
    [[ "$4" == "--auxk-backend-canary" || "$4" == "--health-pause-review" || "$4" == "--early-auxk-canary" ]]
}
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
config="${EXPERIMENT_C_CONFIG:-configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml}"
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
output="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/evaluation/job_${SLURM_JOB_ID}"
mkdir -p "${output}"
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
    -m aspd.multimodel.cli.evaluate_experiment_c_pilot \
    --config "${config}" \
    --static "$2" --training-report "$3" --output "${output}/validation.json" "${@:4}"
