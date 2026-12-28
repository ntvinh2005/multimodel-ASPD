#!/bin/bash
#SBATCH --job-name=toy-pop
#SBATCH --partition=hpg-b200,hpg-rtx6000,hpg-turin
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Train every model of the folders in DIRS in parallel on ONE GPU, then qualify each folder (rule R0).
# Each folder must already hold population.json:  python code/model.py write <table name> runs/<folder>
# CODE is a frozen copy of code/ taken at submission, so later edits cannot reach a running job.
#   export CODE=<copy of code/> DIRS="pop_v2 pop_v2/candidates" STEPS=40000
#   sbatch --export=ALL slurm/population.sbatch
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
CODE=${CODE:-$ROOT/code}; STEPS=${STEPS:-40000}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$CODE"
sha256sum data.py model.py train_models.py stage0.py
nvidia-smi --query-gpu=name,memory.total --format=csv
for d in ${DIRS:?set DIRS}; do
  run="$ROOT/runs/$d"
  for n in $($PY -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))))" "$run/population.json"); do
    $PY -u train_models.py --n "$n" --out "$run" --steps "$STEPS" > "$run/train_$(printf %02d "$n").log" 2>&1 &
  done
done
wait
for d in $DIRS; do
  echo "=== $d"
  tail -q -n 1 "$ROOT/runs/$d"/train_*.log
  $PY -u stage0.py --run "$ROOT/runs/$d" || echo "stage0 FAILED for $d"
done
