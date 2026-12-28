#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-advisory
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
pkg="${1:?Expected scoped advisory package}"
approval="${2:?Expected explicit advisory job approval}"
cd "$pkg"
sha256sum --check artifacts/ADVISORY_TRACE_INPUTS.sha256
exec bash src/run.sh "$pkg/src/advisory_trace_run.py" "$pkg/private/ADVISORY_TRACE_PACKET_V2.json" \
  "$pkg/private/advisory-replay-v2" "$approval" "$pkg/private/advisory-trace-${SLURM_JOB_ID}"
