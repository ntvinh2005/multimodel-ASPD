#!/usr/bin/env bash
#SBATCH --job-name=llama-native-layer-confirmation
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
plan="${2:?Expected a frozen held-out packet}"
manifest="${3:?Expected the sealed input manifest}"
approval="${4:?Expected exact held-out authorization}"
cd "$pkg"
sha256sum -c NATIVE_TOPDOWN_INPUTS.sha256
sha256sum -c "$manifest"
exec bash src/run.sh "$pkg/src/native_layer_confirmation.py" run "$plan" "$manifest" "$approval" \
  "$pkg/private/native-layer-confirmation-$SLURM_JOB_ID"
