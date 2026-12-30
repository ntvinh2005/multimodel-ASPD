#!/usr/bin/env bash
#SBATCH --job-name=aspd-social-1b-continue
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
social_project="${1:?project root}"
social_checkout="${2:?implementation checkout}"
social_run="${3:?continuation runtime directory}"
social_prior="${4:?previous run directory}"
social_entry="$social_checkout/experiments/llama8b-em-social-bias"
social_runtime="$social_project/.codex_runtime"
cd "$social_entry"
sha256sum --check "$social_run/SOURCE.sha256"
sha256sum --check "$social_run/DEPS.sha256"
sha256sum --check "$social_run/PACKET.sha256"
source "$social_runtime/finance-task-discovery-causal.cfQryncT/environment.sh"
export PYTHONPATH="$social_entry:$social_runtime/pre1545-native-recovery.jsfnF5ya:$PYTHONPATH:$social_runtime/finance-l12-causal.jgO5DCmo"
cd "$train"
case "${5:-}" in
  --preflight) exec "$aspd_python" "$social_entry/continue_1b.py" "$social_prior/PACKET.json" "$social_project" "$social_prior/job-57625612" "$social_run/PREFLIGHT.json" --preflight;;
  --cpu-tests) export CUDA_VISIBLE_DEVICES='' ASPD_SOCIAL_PACKET="$social_prior/PACKET.json" ASPD_SOCIAL_ARCHIVE="$social_prior/job-57625612"
    exec "$aspd_python" -m pytest -q "$social_entry/test_social.py" "$social_entry/test_continuation.py";;
  "") exec "$aspd_python" "$social_entry/continue_1b.py" "$social_prior/PACKET.json" "$social_project" "$social_prior/job-57625612" "$social_run/job-${SLURM_JOB_ID:?authorization required}" --attribution-check;;
  *) exit 2;;
esac
