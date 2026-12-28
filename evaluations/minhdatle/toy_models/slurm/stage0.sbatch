#!/bin/bash
#SBATCH --job-name=toy-stage0
#SBATCH --partition=hpg-rtx6000,hpg-turin,hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Stage 0: train the ten toy models in parallel on one GPU, then qualify them (rule R0).
# Usage: sbatch --export=ALL,RUN=pop_v1,STEPS=30000 slurm/stage0.sbatch
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
RUN=${RUN:-pop_v1}; STEPS=${STEPS:-40000}; ONLY=${ONLY:-1 2 3 4 5 6 7 8 9 10}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$ROOT/runs/$RUN"; cd "$ROOT/code"
sha256sum data.py model.py train_models.py stage0.py
nvidia-smi --query-gpu=name,memory.total --format=csv
for n in $ONLY; do
  $PY -u train_models.py --n "$n" --out "$ROOT/runs/$RUN" --steps "$STEPS" > "$ROOT/runs/$RUN/train_$(printf %02d "$n").log" 2>&1 &
done
wait
tail -n 1 "$ROOT"/runs/"$RUN"/train_*.log
$PY -u stage0.py --run "$ROOT/runs/$RUN"
