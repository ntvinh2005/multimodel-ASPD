#!/usr/bin/env bash
#SBATCH --job-name=aspd-repair-sequence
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
package="${1:?absolute runtime path}"
phase="${2:?A or B}"
authorization="${3:?fresh authorization}"
output="${4:?private stage directory}"
shift 4
cd "$package"
sha256sum -c --quiet model_repair/INPUTS.sha256
sha256sum -c --quiet model_repair/sequence/INPUTS.sha256
exec bash src/run.sh "$package/model_repair/sequence/run_sequence.py" "$package" "$phase" \
  --authorization "$authorization" --output "$output" "$@"
