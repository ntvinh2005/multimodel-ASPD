#!/bin/bash
#SBATCH --job-name=toy-lookup
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Lookup population: train every member of the folders in DIRS that has no checkpoint yet, all at once on ONE GPU
# through CUDA MPS, then qualify each folder (rule R0-L, stage0_lookup.py).
# Each folder must already hold population.json, and the members adopted from the survey:
#   python code/model.py write hop_v1 runs/hop_v1 && python code/lookup.py adopt runs/hop_v1
#   python code/model.py write hop_v1_candidates runs/hop_v1/candidates
# CODE is a frozen copy of code/ taken at submission, so later edits cannot reach a running job.
#   export CODE=<copy of code/> DIRS="hop_v1 hop_v1/candidates"
#   sbatch --export=ALL slurm/lookup_population.sbatch
set -uo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
CODE=${CODE:-$ROOT/code}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$CODE"
sha256sum tasks.py model.py train_task.py lookup.py stage0_lookup.py
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv
export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then sleep 2; echo "MPS daemon started"; MPS=1
else echo "MPS daemon did not start: the processes take turns on the GPU"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; MPS=0; fi
for d in ${DIRS:?set DIRS}; do
  run="$ROOT/runs/$d"
  for n in $($PY -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))))" "$run/population.json"); do
    nn=$(printf %02d "$n")
    if [ -f "$run/model_$nn.pt" ]; then echo "$d model $n: checkpoint exists, not trained again"; continue; fi
    $PY -u train_task.py --pop "$run" --n "$n" > "$run/train_$nn.log" 2>&1 &
  done
done
wait
[ "$MPS" = 1 ] && echo quit | nvidia-cuda-mps-control
for d in $DIRS; do
  echo "=== $d"
  grep -l -iE "Traceback|out of memory" "$ROOT/runs/$d"/train_*.log || echo "no run reported an error"
  $PY -u stage0_lookup.py --run "$ROOT/runs/$d" || echo "stage0 FAILED for $d"
done
