#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-olmo-inference
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-olmo-native-%j.out
set -euo pipefail

action="${1:?Supply behavior, localize, or delta}"
case "${action}" in behavior|localize|delta) ;; *) exit 2 ;; esac
reviewed_sha="${2:?Supply the reviewed source commit}"
snapshot_root="${3:?Supply the two verified local model snapshot directories}"
limit="${4:?Supply the bounded discovery-family count}"
cd "${SLURM_SUBMIT_DIR:?Run from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export OMP_NUM_THREADS=4 PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.experiment_c_olmo_milsub \
    --config configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml "${action}" \
    --snapshots "${snapshot_root}" --device cuda --limit "${limit}" \
    --evaluation configs/multimodel/aspd_v3/experiment_c_olmo_milsub_evaluation.yaml \
    --prompts docs/multimodel/results/aspd_experiment_c_olmo_milsub/prompt_families.json \
    --output "${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/native/job_${SLURM_JOB_ID}/${action}.json"
