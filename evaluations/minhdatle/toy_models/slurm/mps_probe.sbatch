#!/bin/bash
#SBATCH --job-name=toy-mps-probe
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Does CUDA MPS work here, and how much faster are several small processes on one GPU with it?
# Six short toy-model trainings at once: first taking turns on the GPU (default), then through MPS; then one alone.
set -uo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=$ROOT/runs/_probe/mps; cd "$CODE"
$PY model.py write pop_v2 "$OUT" > /dev/null
nvidia-smi --query-gpu=name,compute_mode --format=csv
batch() {  # $1 label, rest: model numbers
  label=$1; shift; t0=$(date +%s.%N)
  for n in "$@"; do $PY -u train_models.py --n "$n" --out "$OUT" --steps 400 --eval-every 400 > "$OUT/$label-$n.log" 2>&1 & done
  wait
  t1=$(date +%s.%N)
  ok=$(grep -l '"step": 400' "$OUT"/$label-*.log | wc -l)
  echo "$label: $# processes, $ok finished, wall $(echo "$t1 - $t0" | bc) s, training seconds per process: $(grep -ho '"sec": [0-9.]*' "$OUT"/$label-*.log | cut -d' ' -f2 | tr '\n' ' ')"
}
batch alone 1
batch turns 1 2 3 5 7 9
export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then
  sleep 2; echo "MPS daemon started"
  batch mps 1 2 3 5 7 9
  batch mps24 1 2 3 5 7 9 1 2 3 5 7 9 1 2 3 5 7 9 1 2 3 5 7 9
  echo quit | nvidia-cuda-mps-control; echo "MPS daemon stopped"
  tail -n 5 "$CUDA_MPS_LOG_DIRECTORY"/control.log 2>/dev/null
else
  echo "MPS daemon could not start"
fi
grep -l -iE "error|Traceback" "$OUT"/*.log | head
