#!/usr/bin/env bash
#SBATCH --job-name=aspd-c1-auxk
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c1-auxk-%j.out
set -euo pipefail

test "$#" -eq 1
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment C.1 worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out="${root}/work/out/multimodel/aspd_v3/experiment-c1-matched/evidence/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
python="${root}/repo/.venv/bin/python"
for width in 2048 2304; do
    "${python}" -m aspd.multimodel.cli.benchmark_experiment_c_auxk \
        --device cuda --anchors 2048 --features 8192 --width "${width}" --dead 2719 \
        --iterations 3 --output "${out}/auxk-${width}.json"
done
exec "${python}" -m aspd.multimodel.cli.experiment_c1_matched_sources \
    --config configs/multimodel/aspd_v3/experiment_c1_matched_sources.yaml \
    auxk-receipt --git-sha "$1" --width-2048 "${out}/auxk-2048.json" \
    --width-2304 "${out}/auxk-2304.json" --output "${out}/auxk-receipt.json"
