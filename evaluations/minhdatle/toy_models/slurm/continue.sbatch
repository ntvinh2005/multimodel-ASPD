#!/bin/bash
#SBATCH --job-name=toy-continue
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Continue the component phase of finished runs (continue_comps.py) on ONE GPU through MPS, then evaluate each.
# ARMS is "name|population|source run|continue_comps args;..." passed through the environment (sbatch --export=ALL).
# An arm whose source run has no state.pt is skipped.
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CODE=${CODE:-$ROOT/code}
cd "$CODE"
sha256sum pipeline.py evaluate.py continue_comps.py
IFS=';' read -ra LIST <<< "${ARMS:?set ARMS}"
export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
MPS=0
if nvidia-cuda-mps-control -d; then sleep 2; echo "MPS daemon started"; MPS=1; else unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
for arm in "${LIST[@]}"; do
  IFS='|' read -r name pop src args <<< "$arm"
  if [ ! -f "$ROOT/runs/$pop/$src/state.pt" ]; then echo "$name skipped: no $pop/$src/state.pt"; continue; fi
  out="$ROOT/runs/$pop/$name"; mkdir -p "$out"
  ( $PY -u continue_comps.py --pop "$ROOT/runs/$pop" --run "$ROOT/runs/$pop/$src" --out "$out" $args > "$out/continue.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$pop" --run "$out" --split confirmation --skip-use > "$out/eval_confirmation.log" 2>&1 \
    && echo "$name finished" || echo "$name FAILED" ) &
done
wait
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; fi
for arm in "${LIST[@]}"; do
  IFS='|' read -r name pop src args <<< "$arm"
  echo "=== $name"; grep -E "^rules" "$ROOT/runs/$pop/$name/eval_confirmation.log" | cut -c1-300 || true
done
