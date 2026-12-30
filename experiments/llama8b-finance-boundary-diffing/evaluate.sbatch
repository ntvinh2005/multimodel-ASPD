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
boundary_run_dir="${3:?frozen runtime directory}"
cd "$checkout/experiments/llama8b-finance-boundary-diffing"
sha256sum -c "$boundary_run_dir/SOURCE.sha256"
sha256sum -c "$boundary_run_dir/DEPS.sha256"
entry="$PWD/run.py"
boundary_runtime="$project/.codex_runtime"
source "$boundary_runtime/finance-task-discovery-causal.cfQryncT/environment.sh"
export PYTHONPATH="$boundary_runtime/llama8b-finance-experiment2/src:$boundary_runtime/llama8b-em-experiment1/src:$boundary_runtime/llama8b-em-phase2-repair-20261226:$boundary_runtime/llama8b-em-phase1-20261226:$boundary_runtime/pre1545-native-recovery.jsfnF5ya:$PYTHONPATH:$boundary_runtime/finance-credit-tablet.UxRIlgPR:$boundary_runtime/finance-l12-causal.jgO5DCmo"
cd "$train"
if [[ ${4:-} == --preflight ]]; then
    exec "$aspd_python" "$entry" "$boundary_run_dir/PACKET.json" "$project" "$boundary_run_dir/preflight.json" --preflight
fi
if [[ ${4:-} == --cpu-tests ]]; then
    export ASPD_PROJECT_ROOT="$project" CUDA_VISIBLE_DEVICES=''
    exec "$aspd_python" -m pytest -q "${entry%/*}/test_interchange.py" "${entry%/*}/test_readback.py"
fi
args=()
if [[ ${4:-} == --resume ]]; then
    args=(--resume-from "${5:?previous run directory}" --resume-receipt "$boundary_run_dir/RESUME_INPUT.json")
fi
exec "$aspd_python" "$entry" "$boundary_run_dir/PACKET.json" "$project" "$boundary_run_dir/job-${SLURM_JOB_ID:?Slurm allocation required}" "${args[@]}"
