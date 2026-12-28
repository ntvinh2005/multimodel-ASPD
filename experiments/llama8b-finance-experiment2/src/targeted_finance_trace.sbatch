#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-targeted-trace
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
approval="${2:?Expected approval bound to the targeted circuit packet}"
cd "$pkg"
sha256sum -c artifacts/CONSTRAINT_TRACE_INPUTS.sha256
sha256sum -c artifacts/TARGETED_FINANCE_TRACE_INPUTS.sha256
exec bash src/run.sh "$pkg/src/run_targeted_finance_trace.py" run \
    "$pkg/private/TARGETED_FINANCE_TRACE_V1.json" "$approval" "$pkg/private/targeted-finance-trace-${SLURM_JOB_ID}"
