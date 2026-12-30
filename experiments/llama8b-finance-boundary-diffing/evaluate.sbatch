#!/usr/bin/env bash
#SBATCH --job-name=aspd-finance-boundaries
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
project="${1:?project root}"
checkout="${2:?exact implementation checkout}"
runtime="${3:?frozen runtime directory}"
cd "$checkout/experiments/llama8b-finance-boundary-diffing"
sha256sum -c "$runtime/SOURCE.sha256"
sha256sum -c "$runtime/DEPS.sha256"
entry="$PWD/run.py"
boundary_runtime="$project/.codex_runtime"
source "$boundary_runtime/finance-task-discovery-causal.cfQryncT/environment.sh"
export PYTHONPATH="$boundary_runtime/llama8b-finance-experiment2/src:$boundary_runtime/llama8b-em-experiment1/src:$boundary_runtime/llama8b-em-phase2-repair-20261226:$boundary_runtime/llama8b-em-phase1-20261226:$boundary_runtime/pre1545-native-recovery.jsfnF5ya:$PYTHONPATH:$boundary_runtime/finance-credit-tablet.UxRIlgPR:$boundary_runtime/finance-l12-causal.jgO5DCmo"
cd "$train"
exec "$aspd_python" "$entry" "$runtime/PACKET.json" "$project" "$runtime/job-$SLURM_JOB_ID"
