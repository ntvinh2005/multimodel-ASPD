#!/bin/bash
#SBATCH --job-name=toy-shared
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Design 2 (one shared on/off pattern). Runs the configurations in SPECS in parallel on ONE GPU, evaluates each,
# then compares every run that has late models with the joint run named in JOINT.
# SPECS is "name:pipeline args;name:pipeline args". It contains commas, so pass it through the environment:
#   export POP=pop_v1 JOINT=joint_v2 SPECS="joint_v2:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0;primary_v2:--s0 1,2,5,8 --seed 0"
#   export CODE=<frozen copy of code/>     (so that later edits cannot reach a running job)
#   export COMPARE=sched_                  (optional: run compare_schedules.py over the runs with this prefix)
#   sbatch --export=ALL slurm/pipeline.sbatch
# One process holds several GB of GPU memory during the component steps: B200 only.
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=${POP:-pop_v1}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CODE=${CODE:-$ROOT/code}
cd "$CODE"
sha256sum data.py model.py pipeline.py evaluate.py regret.py
nvidia-smi --query-gpu=name,memory.total --format=csv
IFS=';' read -ra LIST <<< "${SPECS:?set SPECS}"
# Pre-flight: two steps of every phase and one evaluation at full size, so that a run that does not fit in
# GPU memory stops here in a minute or two and not after the dictionary phase.
PRE=${SLURM_TMPDIR:-/tmp}/preflight_$SLURM_JOB_ID
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  mkdir -p "$PRE/$name"
  if $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$PRE/$name" $args --steps-dict 2 --steps-late 2 --steps-comps 2 > "$PRE/$name.log" 2>&1 \
     && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$PRE/$name" --split validation --skip-use >> "$PRE/$name.log" 2>&1; then
    echo "pre-flight $name ok: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) in use after, $SECONDS s"
  else
    echo "pre-flight $name FAILED"; tail -5 "$PRE/$name.log"; exit 1
  fi
done
rm -rf "$PRE"
# Several runs on one GPU: share it through CUDA MPS (about twice the throughput of taking turns).
MPS=0
if [ "${#LIST[@]}" -gt 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-$SLURM_JOB_ID
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then sleep 2; echo "MPS daemon started"; MPS=1
  else echo "MPS daemon did not start: the runs take turns on the GPU"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
fi
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  out="$ROOT/runs/$POP/$name"; mkdir -p "$out"
  ( $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$out" $args > "$out/pipeline.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split validation --skip-use > "$out/eval_validation.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1 \
    && echo "$name finished" || echo "$name FAILED" ) &
done
wait
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
if [ -n "${JOINT:-}" ] && [ -f "$ROOT/runs/$POP/$JOINT/state.pt" ]; then
  for spec in "${LIST[@]}"; do
    name=${spec%%:*}
    [ "$name" = "$JOINT" ] && continue
    [ -f "$ROOT/runs/$POP/$name/state.pt" ] || continue
    $PY -u regret.py --pop "$ROOT/runs/$POP" --run "$ROOT/runs/$POP/$name" --joint "$ROOT/runs/$POP/$JOINT" > "$ROOT/runs/$POP/$name/regret.log" 2>&1 || echo "$name regret FAILED"
  done
fi
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; echo "=== $name"
  grep -E "^health|^labels|^rules|^Q1|^  [a-z_0-9]+ +[A-Z0-9]+: used" "$ROOT/runs/$POP/$name/eval_confirmation.log" | cut -c1-600 || true
  cat "$ROOT/runs/$POP/$name/regret.log" 2>/dev/null || true
done
if [ -n "${COMPARE:-}" ]; then
  $PY -u compare_schedules.py --pop "$ROOT/runs/$POP" --prefix "$COMPARE" || echo "compare FAILED"
fi
