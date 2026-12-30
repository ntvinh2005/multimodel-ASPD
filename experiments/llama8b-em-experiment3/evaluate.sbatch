#!/usr/bin/env bash
#SBATCH --job-name=aspd-model-repair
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
package="${1:?Experiment 1 runtime path}"
phase="${2:?A or B}"
approval="${3:?Fresh phase-specific authorization}"
shift 3
cd "$package"
sha256sum -c model_repair/INPUTS.sha256
exec bash src/run.sh "$package/model_repair/run_repair.py" "$package" "$phase" \
  "$package/model_repair/FROZEN_PACKET.json" --authorization "$approval" \
  --output "$package/model_repair/run-$SLURM_JOB_ID" "$@"
