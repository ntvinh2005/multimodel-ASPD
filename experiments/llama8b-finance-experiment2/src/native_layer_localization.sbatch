#!/usr/bin/env bash
#SBATCH --job-name=llama-native-layer-localization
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
pkg="${1:?Expected absolute experiment package directory}"
plan="${2:?Expected a frozen plan}"
manifest="${3:?Expected a phase-specific source manifest}"
approval="${4:?Expected separate authorization for this exact phase}"
shift 4
cd "$pkg"
sha256sum -c NATIVE_TOPDOWN_INPUTS.sha256
sha256sum -c "$manifest"
exec bash src/run.sh "$pkg/src/run_native_layer_localization.py" "$plan" \
  "$pkg/private/NATIVE_TOPDOWN_V1.json" "$pkg/private/NATIVE_TOPDOWN_MEASURED_57358713.json" \
  "$manifest" "$approval" "$pkg/private/native-layer-localization-$SLURM_JOB_ID" "$@"
