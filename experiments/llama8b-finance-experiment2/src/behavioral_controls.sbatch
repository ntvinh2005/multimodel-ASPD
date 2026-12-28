#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-behavior-controls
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
pkg="${1:?Experiment 2 package directory required}"
approval="${2:?Fresh approval bound to the behavioral packet required}"
cd "$pkg"
sha256sum -c artifacts/CONSTRAINT_TRACE_INPUTS.sha256
sha256sum -c artifacts/BEHAVIORAL_CONTROLS_INPUTS.sha256
exec bash src/run.sh "$pkg/src/run_behavioral_controls.py" run \
    "$pkg/private/BEHAVIORAL_CONTROLS_V2.json" "$approval" \
    "$pkg/private/behavioral-controls-${SLURM_JOB_ID}"
