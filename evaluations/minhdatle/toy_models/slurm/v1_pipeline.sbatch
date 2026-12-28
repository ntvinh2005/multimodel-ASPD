#!/bin/bash
#SBATCH --job-name=toy-pipeline
#SBATCH --partition=hpg-b200,hpg-rtx6000,hpg-turin
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Runs one or more pipeline configurations in parallel on ONE GPU, then evaluates each.
# Usage: sbatch --export=ALL,POP=pop_v1,SPECS="primary_s0:--s0 1,2,5,8 --seed 0;joint_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0" slurm/v1_pipeline.sbatch
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=${POP:-pop_v1}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$ROOT/code/v1"   # DESIGN 1, kept to reproduce run 1
sha256sum ../data.py ../model.py pipeline.py evaluate.py
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ -n "${VARIANTS:-}" ]; then            # optional: train candidate one-layer variants on the same GPU
  mkdir -p "$ROOT/runs/$POP/variants"
  for n in $VARIANTS; do
    $PY -u ../train_models.py --n "$n" --out "$ROOT/runs/$POP/variants" --steps 40000 > "$ROOT/runs/$POP/variants/train_$n.log" 2>&1 &
  done
fi
for name in ${EVAL_ONLY:-}; do              # optional: re-evaluate existing runs with the current evaluate.py
  out="$ROOT/runs/$POP/$name"
  ( $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1 && echo "$name re-evaluated" || echo "$name re-evaluation FAILED" ) &
done
IFS=';' read -ra LIST <<< "${SPECS:-}"
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  out="$ROOT/runs/$POP/$name"; mkdir -p "$out"
  ( $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$out" $args > "$out/pipeline.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split validation --skip-use > "$out/eval_validation.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1 \
    && echo "$name finished" || echo "$name FAILED" ) &
done
wait
for spec in "${LIST[@]}"; do name=${spec%%:*}; echo "=== $name"; tail -n 22 "$ROOT/runs/$POP/$name/eval_confirmation.log" || true; done
