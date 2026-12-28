#!/usr/bin/env bash
#SBATCH --job-name=llama8b-finance-risk-followup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
pkg="${1:?Specify the Experiment 2 package}"
approval="${2:?Specify exact continuation approval}"
cd "$pkg"
sha256sum --check artifacts/CONTINUATION_INPUTS.sha256
sha256sum --check artifacts/SOURCE_AND_INPUTS.sha256
sha256sum --check artifacts/PHASE_A_OUTPUTS.sha256
exec bash src/run.sh "$pkg/src/continue_finance.py" "$pkg/artifacts/TASKS_V1.json" \
    "$pkg/private/phase-a-v1" "$approval" "$pkg/private/finance-followup-${SLURM_JOB_ID}"
