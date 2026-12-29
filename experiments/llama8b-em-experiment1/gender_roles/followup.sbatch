#!/usr/bin/env bash
#SBATCH --job-name=gender-aspd-followup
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
package="${1:?Specify the experiment package}"
packet="${2:?Specify the frozen probe packet}"
receipt="${3:?Requires explicit GPU allocation authorization}"
manifest="${4:?Specify the sealed evaluation inputs}"
cd "$package"
sha256sum -c "$manifest"
exec bash src/run.sh "$package/gender_roles/followup.py" "$package" "$packet" \
  --authorization "$receipt" --out "$package/gender_roles/run-$SLURM_JOB_ID"
