#!/usr/bin/env bash
#SBATCH --job-name=llama8b-finance-exp2-phase-a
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
package="${1:?Specify the frozen Experiment 2 package directory}"
approval="${2:?Specify separately authorized Phase A receipt}"
out="${3:?Specify the Phase A result namespace}"
cd "$package"
sha256sum --check artifacts/SOURCE_AND_INPUTS.sha256
exec bash src/run.sh "$package/src/phase_a.py" "$package/artifacts/TASKS_V1.json" \
    "$package/artifacts/VERIFIED_SOURCES.json" "$approval" "$out"
