#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-factual-confirm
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
pkg="${1:?Expected Experiment 2 package}"
authorization="${2:?Expected approval for the new frozen packet}"
cd "$pkg"
sha256sum --check artifacts/CONSTRAINT_TRACE_INPUTS.sha256
sha256sum --check artifacts/FACTUAL_CONFIRMATION_INPUTS.sha256
exec bash "$pkg/src/run.sh" "$pkg/src/run_factual_confirmation.py" \
    "$pkg/private/FACTUAL_CONFIRMATION_V1.json" "$authorization" \
    "$pkg/private/factual-confirmation-${SLURM_JOB_ID}"
