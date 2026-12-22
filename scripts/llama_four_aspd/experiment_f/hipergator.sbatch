#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Supply site-specific account, partition, GPU count, RAM and time at launch.
set -euo pipefail
cd "${ASPD_CHECKOUT:-${SLURM_SUBMIT_DIR:?}}"
exec bash scripts/llama_four_aspd/experiment_f/job.sh "$@"
