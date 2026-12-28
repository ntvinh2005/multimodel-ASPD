#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-risk-confirm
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
pkg="${1:?Specify the confirmation package directory}"
approval="${2:?Specify the separately authorized confirmation receipt}"
cd "$pkg"
sha256sum --check artifacts/RISK_CONFIRMATION_INPUTS.sha256
exec bash src/run.sh "$pkg/src/confirm_risk.py" \
  "$pkg/private/RISK_CONFIRMATION_V4.json" "$pkg/private/finance-followup-57245473" "$approval" \
  "$pkg/private/risk-confirmation-${SLURM_JOB_ID}"
