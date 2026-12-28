#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-authentic-trace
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
pkg="${1:?Expected Experiment 2 package directory}"
approval="${2:?Expected authorization for this exact follow-up}"
cd "$pkg"
sha256sum -c artifacts/CONSTRAINT_TRACE_INPUTS.sha256
sha256sum -c artifacts/AUTHENTIC_ADVICE_INPUTS.sha256
sha256sum -c artifacts/AUTHENTIC_FOLLOWUP_INPUTS.sha256
exec bash src/run.sh "$pkg/src/run_authentic_followup.py" "$pkg/private/AUTHENTIC_CAUSAL_FOLLOWUP_V1.json" \
    "$pkg/private/AUTHENTIC_ADVICE_MEASURED_57294096.json" "$pkg/artifacts/AUTHENTIC_FOLLOWUP_INPUTS.sha256" \
    "$approval" "$pkg/private/authentic-followup-${SLURM_JOB_ID}"
