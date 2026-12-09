#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-olmo-training
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=5-00:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-olmo-training-%j.out
set -euo pipefail

stage="${1:?Supply preflight, pilot, or production}"
steps="${2:?Supply the exact cumulative optimizer step ceiling}"
reviewed_sha="${3:?Supply the reviewed source commit}"
authorization="${4:?Supply the Experiment C authorization}"
evidence="${5:?Supply the Experiment C evidence manifest}"
case "${stage}" in
    preflight) mode=preflight; test "$#" -eq 5 ;;
    pilot) mode=pilot; test "$#" -eq 6; [[ "${steps}" == 500 || "${steps}" == 1221 ]] ;;
    production) mode=main; test "$#" -eq 6 ;;
    *) exit 2 ;;
esac
resume=()
if [[ "${mode}" != preflight ]]; then
    resume=(--resume-checkpoint "${6:?Supply the exact admitted predecessor}")
fi
cd "${SLURM_SUBMIT_DIR:?Run from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
config="${EXPERIMENT_C_CONFIG:-configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml}"
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Both ranks validate admission again before NCCL and before any optimizer exists.
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
    -m aspd.multimodel.cli.train_aspd_v3_2b --config "${config}" \
    --mode "${mode}" --strategy model_owned --max-steps "${steps}" \
    --run-dir "${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/training/job_${SLURM_JOB_ID}" \
    --experiment-c-authorization "${authorization}" --experiment-c-evidence "${evidence}" "${resume[@]}"
