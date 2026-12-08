#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-olmo-training-guard
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=5-00:00:00
set -euo pipefail

stage="${1:?Supply preflight, pilot, or production}"
steps="${2:?Supply the exact cumulative optimizer step ceiling}"
reviewed_sha="${3:?Supply the reviewed source commit}"
authorization="${4:?Supply the Experiment C authorization}"
evidence="${5:?Supply the Experiment C evidence manifest}"
cd "${SLURM_SUBMIT_DIR:?Run from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1
# The reviewed preparation release stops at admission, before importing the trainer.
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.experiment_c_olmo_milsub \
    --config configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml training-admission \
    --stage "${stage}" --steps "${steps}" --authorization "${authorization}" --evidence "${evidence}"
