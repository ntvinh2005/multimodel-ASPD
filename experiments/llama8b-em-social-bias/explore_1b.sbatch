#!/usr/bin/env bash
#SBATCH --job-name=aspd-social-1b-causal
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
explore_project="${1:?project root}"
explore_checkout="${2:?implementation checkout}"
explore_stage="${3:?exploration runtime directory}"
explore_origin="${4:?original screening stage}"
explore_previous="${5:?v2 job directory}"
explore_current="${6:?v3 job directory}"
explore_entry="$explore_checkout/experiments/llama8b-em-social-bias"
explore_runtime="$explore_project/.codex_runtime"
cd "$explore_entry"
sha256sum --check "$explore_stage/SOURCE.sha256"
sha256sum --check "$explore_stage/DEPS.sha256"
sha256sum --check "$explore_stage/INPUTS.sha256"
source "$explore_runtime/finance-task-discovery-causal.cfQryncT/environment.sh"
export PYTHONPATH="$explore_entry:$explore_runtime/pre1545-native-recovery.jsfnF5ya:$PYTHONPATH:$explore_runtime/finance-l12-causal.jgO5DCmo"
cd "$train"
explore_args=("$explore_stage/DISCOVERY.json" "$explore_origin/PACKET.json" "$explore_project" "$explore_origin/job-57625612" "$explore_previous" "$explore_current")
case "${7:-}" in
  --preflight) exec "$aspd_python" "$explore_entry/explore_1b.py" "${explore_args[@]}" "$explore_stage/PREFLIGHT.json" --preflight;;
  --cpu-tests) export CUDA_VISIBLE_DEVICES='' ASPD_SOCIAL_PACKET="$explore_origin/PACKET.json" ASPD_SOCIAL_ARCHIVE="$explore_origin/job-57625612"
    exec "$aspd_python" -m pytest -q "$explore_entry/test_social.py" "$explore_entry/test_continuation.py" "$explore_entry/test_exploration.py";;
  "") exec "$aspd_python" "$explore_entry/explore_1b.py" "${explore_args[@]}" "$explore_stage/job-${SLURM_JOB_ID:?authorization required}";;
  *) exit 2;;
esac
