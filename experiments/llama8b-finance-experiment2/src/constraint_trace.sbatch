#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-constraints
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
pkg="${1:?Expected scoped constraint package}"
approval="${2:?Expected explicit constraint job approval}"
cd "$pkg"
sha256sum --check artifacts/CONSTRAINT_TRACE_INPUTS.sha256
exec bash src/run.sh "$pkg/src/constraint_run.py" "$pkg/private/CONSTRAINT_PACKET_V3.json" \
  "$pkg/private/CONSTRAINT_AUDIT_57264697.json" "$approval" "$pkg/private/family-constraint-${SLURM_JOB_ID}"
