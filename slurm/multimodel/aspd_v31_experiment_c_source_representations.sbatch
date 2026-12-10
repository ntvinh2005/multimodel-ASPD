#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-source-reps
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-source-reps-%j.out
set -euo pipefail

test "$#" -eq 2
cd "${SLURM_SUBMIT_DIR:?An authorized Slurm allocation is required}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
protocol=configs/multimodel/aspd_v3/experiment_c_source_representations.json
test "$(sha256sum "$protocol" | cut -d' ' -f1)" = "$2"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python="${root}/repo/.venv/bin/python"
out="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/source-representations/job_${SLURM_JOB_ID}"
"$python" -m aspd.multimodel.cli.experiment_c_source_representations --protocol "$protocol" --output "$out"
exec "$python" -m aspd.multimodel.cli.report_experiment_c_source_representations --cache "$out" --output "$out/analysis"
