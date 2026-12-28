#!/usr/bin/env bash
#SBATCH --job-name=llama8b-finance-exp2-trace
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
pkg="${1:?Specify the frozen package directory}"
phase="${2:?Select a separately approved phase}"
shift 2
case "$phase" in
  bc) program=phase_bc.py ;;
  d) program=phase_d.py ;;
  targeted_replay) program=targeted_replay.py ;;
  *) exit 2 ;;
esac
cd "$pkg"
sha256sum --check artifacts/SOURCE_AND_INPUTS.sha256
exec bash "$pkg/src/run.sh" "$pkg/src/$program" "$@"
