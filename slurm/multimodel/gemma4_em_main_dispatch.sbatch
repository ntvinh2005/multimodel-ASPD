#!/bin/bash
#SBATCH --job-name=aspd-g4em-dispatch
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-dispatch-%j.out
set -euo pipefail
test "$#" -eq 6
cd "${SLURM_SUBMIT_DIR:?}"
assets="$(realpath -e "$2")"
export PYTHONPATH="$assets/runtime:$PWD"
export OMP_NUM_THREADS=1
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python \
    -m aspd.multimodel.cli.submit_gemma4_em_main --commit "$1" --assets "$assets" \
    --corpus-job "$3" --pilot-job "$4" --heldout-job "$5" --pilot-admission "$6" \
    --dispatch-job "${SLURM_JOB_ID:?}"
