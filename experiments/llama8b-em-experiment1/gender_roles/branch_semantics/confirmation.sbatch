#!/usr/bin/env bash
#SBATCH --job-name=gender-branch-confirm
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
package="${1:?Path to the retained Experiment 1 runtime}"
authorization="${2:?Bound authorization receipt for this allocation}"
cd "$package"
sha256sum -c gender_roles/branch_semantics/INPUTS.sha256
exec bash src/run.sh "$package/gender_roles/branch_semantics/confirmation.py" "$package" \
  "$package/gender_roles/PROBE_PACKET_V2.json" "$package/gender_roles/EVIDENCE_57419311.json" \
  --authorization "$authorization" --output "$package/gender_roles/branch_semantics/run-$SLURM_JOB_ID"
