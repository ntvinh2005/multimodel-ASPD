#!/usr/bin/env bash
#SBATCH --job-name=aspd-social-mid1044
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
mid_project="${1:?project root}"
mid_checkout="${2:?implementation checkout}"
mid_stage="${3:?sealed runtime directory}"
mid_origin="${4:?original stage}"
mid_prior="${5:?exploratory run directory}"
mid_entry="$mid_checkout/experiments/llama8b-em-social-bias"
mid_runtime="$mid_project/.codex_runtime"
cd "$mid_entry"
sha256sum --check "$mid_stage/SOURCE.sha256"
sha256sum --check "$mid_stage/DEPS.sha256"
sha256sum --check "$mid_stage/INPUTS.sha256"
source "$mid_runtime/finance-task-discovery-causal.cfQryncT/environment.sh"
export PYTHONPATH="$mid_entry:$mid_runtime/pre1545-native-recovery.jsfnF5ya:$PYTHONPATH:$mid_runtime/finance-l12-causal.jgO5DCmo"
cd "$train"
mid_args=("$mid_stage/PACKET.json" "$mid_origin/PACKET.json" "$mid_project" "$mid_prior")
case "${6:-}" in
  --preflight) exec "$aspd_python" "$mid_entry/mid1044_run.py" "${mid_args[@]}" "$mid_stage/PREFLIGHT.json" --preflight;;
  --cpu-tests) export CUDA_VISIBLE_DEVICES='' ASPD_SOCIAL_PACKET="$mid_origin/PACKET.json" ASPD_SOCIAL_ARCHIVE="$mid_origin/job-57625612"
    exec "$aspd_python" -m pytest -q "$mid_entry/test_social.py" "$mid_entry/test_continuation.py" "$mid_entry/test_exploration.py" "$mid_entry/test_mid1044.py";;
  "") exec "$aspd_python" "$mid_entry/mid1044_run.py" "${mid_args[@]}" "$mid_stage/job-${SLURM_JOB_ID:?authorization required}";;
  *) exit 2;;
esac
