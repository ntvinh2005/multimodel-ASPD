#!/bin/bash
#SBATCH --job-name=toy-h1-amort
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Hypothesis 1 (Extreme Amortization): runs 4 controlled de-amortization arms in SPECS in parallel on ONE B200 GPU via MPS,
# evaluates each arm (validation + confirmation), runs night_sharing.py, and prints compare_amortization.py against
# existing BASELINES.
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=${POP:-hop_v1}
CODE=${CODE:-$ROOT/runs/_code/h1_amort_1220_hop_v1}
DEFAULT_BASELINES="joint_staged_s0,joint_staged_C2048_K8_s0,joint_staged_C2048_K32_s0"
BASELINES=${BASELINES:-$DEFAULT_BASELINES}
DEFAULT_SPECS="h1_a1_foursite_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site --readout mean;h1_a2_flatten_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode pre_mid --readout flatten;h1_a12_foursite_flatten_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site --readout flatten;h1_a3_premid_K16_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode pre_mid --readout mean --K 16"
SPECS=${SPECS:-$DEFAULT_SPECS}

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$CODE"
echo "CODE=$CODE POP=$POP"
sha256sum data.py model.py pipeline.py evaluate.py regret.py night_sharing.py compare_amortization.py
nvidia-smi --query-gpu=name,memory.total --format=csv
IFS=';' read -ra LIST <<< "$SPECS"

# Pre-flight: 2 steps of every phase + validation eval at full size to verify GPU memory fit in ~1-2 min.
PRE=${SLURM_TMPDIR:-/tmp}/preflight_${SLURM_JOB_ID:-local}
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  mkdir -p "$PRE/$name"
  if $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$PRE/$name" $args --steps-dict 2 --steps-late 2 --steps-comps 2 > "$PRE/$name.log" 2>&1 \
     && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$PRE/$name" --split validation --skip-use >> "$PRE/$name.log" 2>&1; then
    echo "pre-flight $name ok: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) in use after, $SECONDS s"
  else
    echo "pre-flight $name FAILED"; tail -20 "$PRE/$name.log"; exit 1
  fi
done
rm -rf "$PRE"

# Share ONE GPU across arms via CUDA MPS.
MPS=0
if [ "${#LIST[@]}" -gt 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-${SLURM_JOB_ID:-local}
  export CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-${SLURM_JOB_ID:-local}
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then sleep 2; echo "MPS daemon started"; MPS=1
  else echo "MPS daemon did not start: runs share GPU sequentially/time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
fi

NAMES=()
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  NAMES+=("$name")
  out="$ROOT/runs/$POP/$name"; mkdir -p "$out"
  ( $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$out" $args > "$out/pipeline.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split validation --skip-use > "$out/eval_validation.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1 \
    && $PY -u night_sharing.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation --out "$out/sharing.json" > "$out/sharing.log" 2>&1 \
    && echo "$name finished" || echo "$name FAILED" ) &
done
wait
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi

for name in "${NAMES[@]}"; do
  echo "=== $name"
  grep -E "^health|^labels|^rules|^Q1|^  [a-z_0-9]+ +[A-Z0-9]+: used" "$ROOT/runs/$POP/$name/eval_confirmation.log" | cut -c1-600 || true
done

NEW_CSV=$(IFS=,; echo "${NAMES[*]}")
ALL_RUNS="${BASELINES:+$BASELINES,}$NEW_CSV"
mkdir -p "$ROOT/runs/$POP/checks"
$PY -u compare_amortization.py --pop "$ROOT/runs/$POP" --runs "$ALL_RUNS" --split confirmation \
  --out "$ROOT/runs/$POP/checks/compare_h1_${SLURM_JOB_ID:-local}.json"
