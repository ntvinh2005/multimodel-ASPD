#!/usr/bin/env bash
#SBATCH --job-name=aspd-static-correction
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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
checkout="${1:?clean Git checkout}"
project="${2:?project root}"
prepared="${3:?verified direction bundle}"
phase="${4:?screen, confirm or transfer}"
owner="${5:?native model owner}"
output="${6:?unique run directory}"
budget="${7:?bounded runtime seconds}"
decision="${8:-}"
pkg="$checkout/experiments/llama8b-parameter-correction"
cd "$pkg"
sha256sum -c "$prepared/SOURCE.sha256"
cd "$checkout"
export PYTHONPATH="$checkout"
deadline=$(( $(date +%s) + budget ))
args=()
if [[ -n "$decision" ]]; then
  args+=(--decision "$decision")
fi
exec "$project/.venv/bin/python" "$pkg/run.py" "$project" "$pkg/PROTOCOL.json" "$output" \
  --prepared "$prepared" --preflight-receipt "$prepared/NATIVE_PREFLIGHT.json" \
  --phase "$phase" --owner "$owner" --deadline "$deadline" "${args[@]}"
