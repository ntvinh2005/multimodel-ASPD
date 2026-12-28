#!/usr/bin/env bash
#SBATCH --job-name=llama-finance-native-topdown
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
approval="${2:?Expected authorization for this exact phase}"
phase="${3:?Expected window or outside}"
shift 3
cd "$pkg"
sha256sum -c artifacts/NATIVE_TOPDOWN_INPUTS.sha256
exec bash src/run.sh "$pkg/src/run_native_topdown.py" "$phase" \
    "$pkg/private/NATIVE_TOPDOWN_V1.json" "$pkg/artifacts/NATIVE_TOPDOWN_INPUTS.sha256" "$approval" \
    "$pkg/private/AUTHENTIC_ADVICE_MEASURED_57294096.json" \
    "$pkg/private/AUTHENTIC_CAUSAL_FOLLOWUP_MEASURED_57298272.json" \
    "$pkg/private/native-topdown-$SLURM_JOB_ID" "$@"
