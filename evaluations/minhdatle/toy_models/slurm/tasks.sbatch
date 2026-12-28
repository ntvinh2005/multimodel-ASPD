#!/bin/bash
#SBATCH --job-name=toy-tasks
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Difficulty survey: the runs listed in RUNS ("task arch steps;task arch steps;..."), all at once on ONE GPU.
# The processes share the GPU through CUDA MPS (measured here on 13 Dec: about twice the throughput of taking
# turns); one CPU per process. If the MPS daemon does not start, they take turns as before.
#   export CODE=<frozen copy of code/> OUT=tasks_v2 RUNS="hop12 d128-L1-H4-ff512-silu 60000;mul3 d128-L2-H4-ff512-silu 60000"
#   sbatch --export=ALL slurm/tasks.sbatch
set -uo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
CODE=${CODE:-$ROOT/code}; SEED=${SEED:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUTDIR="$ROOT/runs/${OUT:?set OUT}"; mkdir -p "$OUTDIR"; cd "$CODE"
sha256sum tasks.py model.py train_task.py
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv
export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then sleep 2; echo "MPS daemon started"; MPS=1
else echo "MPS daemon did not start: the processes take turns on the GPU"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; MPS=0; fi
IFS=';' read -ra LIST <<< "${RUNS:?set RUNS}"
for item in "${LIST[@]}"; do
  read -r task arch steps <<< "$item"
  $PY -u train_task.py --task "$task" --arch "$arch" --seed "$SEED" --out "$OUTDIR" --steps "$steps" --save-model > "$OUTDIR/${task}_${arch}_s${SEED}.log" 2>&1 &
done
wait
[ "$MPS" = 1 ] && echo quit | nvidia-cuda-mps-control
grep -l -iE "Traceback|out of memory" "$OUTDIR"/*.log || echo "no run reported an error"
$PY task_table.py --dir "$OUTDIR"
