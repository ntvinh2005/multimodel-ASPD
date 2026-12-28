#!/bin/bash
#SBATCH --job-name=toy-nat-h3
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Sanity check of winning Output-Grounded 4-Site (four_site_out + shared MeanPool gate) on nat_v1
# (10 naturally trained 5-digit addition models mixing widths d=128/256, d_ff=128/512, heads 1/4/8, depths 1/2/3, and SiLU/GELU):
#   1. nat_h3a_outsite_C1024_K16_s0    : joint S0=1..10, four_site_out, shared gate, C=1024, K=16
#   2. nat_h3b_outsite_C1024_K32_s0    : joint S0=1..10, four_site_out, shared gate, C=1024, K=32 (matches nat_joint_K32_s0 rank)
#   3. nat_h3_d4_outsite_C1024_K16_s0  : diverse 4-model initial set S0=1,5,7,9 + 6 late models (incl. L3) -> regret.py
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=${POP:-nat_v1}
CODE=${CODE:-$ROOT/runs/_code/nat_h3_outsite_1222}
DEFAULT_BASELINES="nat_joint_s0,nat_joint_K32_s0,nat_d4_s0"
BASELINES=${BASELINES:-$DEFAULT_BASELINES}

DEFAULT_SPECS="nat_h3a_outsite_C1024_K16_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged --C 1024 --K 16"
DEFAULT_SPECS+=";nat_h3b_outsite_C1024_K32_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged --C 1024 --K 32"
DEFAULT_SPECS+=";nat_h3_d4_outsite_C1024_K16_s0:--s0 1,5,7,9 --seed 0 --site-mode four_site_out --schedule staged --C 1024 --K 16"
SPECS=${SPECS:-$DEFAULT_SPECS}

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ ! -d "$CODE" ]; then
  echo "Snapshotting code from $ROOT/code into $CODE"
  mkdir -p "$CODE"
  cp -a "$ROOT"/code/*.py "$CODE"/
fi

cd "$CODE"
echo "CODE=$CODE POP=$POP"
sha256sum data.py model.py pipeline.py evaluate.py regret.py night_sharing.py compare_amortization.py
nvidia-smi --query-gpu=name,memory.total --format=csv
IFS=';' read -ra LIST <<< "$SPECS"

# Pre-flight: 2 steps of every phase + validation eval at full size to verify mixed-width/GELU shapes & VRAM fit.
PRE=${SLURM_TMPDIR:-/tmp}/preflight_${SLURM_JOB_ID:-local}
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  mkdir -p "$PRE/$name"
  if $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$PRE/$name" $args --steps-dict 2 --steps-late 2 --steps-comps 2 > "$PRE/$name.log" 2>&1 \
     && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$PRE/$name" --split validation --skip-use >> "$PRE/$name.log" 2>&1; then
    echo "pre-flight $name ok: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) in use after, $SECONDS s"
  else
    echo "pre-flight $name FAILED"; tail -25 "$PRE/$name.log"; exit 1
  fi
done
rm -rf "$PRE"

# Share ONE GPU across the 3 training arms via CUDA MPS.
MPS=0
if [ "${#LIST[@]}" -gt 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-pipe-${SLURM_JOB_ID:-local}
  export CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps-log-${SLURM_JOB_ID:-local}
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then sleep 2; echo "MPS daemon started"; MPS=1
  else echo "MPS daemon did not start: runs share GPU time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
fi

NAMES=()
for spec in "${LIST[@]}"; do
  name=${spec%%:*}; args=${spec#*:}
  NAMES+=("$name")
  out="$ROOT/runs/$POP/$name"; mkdir -p "$out"
  ( $PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$out" $args > "$out/pipeline.log" 2>&1 \
    && echo "$name training finished" || echo "$name training FAILED" ) &
done
wait
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi

# Evaluate sequentially on the full GPU so evaluation runs at maximum speed with zero VRAM contention.
for name in "${NAMES[@]}"; do
  out="$ROOT/runs/$POP/$name"
  if [ -f "$out/state.pt" ]; then
    $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split validation --skip-use > "$out/eval_validation.log" 2>&1 \
      && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation --skip-use > "$out/eval_confirmation_fast.log" 2>&1 \
      && $PY -u night_sharing.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation --out "$out/sharing.json" > "$out/sharing.log" 2>&1 \
      && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1 \
      && echo "$name eval finished" || echo "$name eval FAILED"
  fi
done

# Compute late-model regret of nat_h3_d4_outsite_C1024_K16_s0 against joint nat_h3a_outsite_C1024_K16_s0.
if [ -f "$ROOT/runs/$POP/nat_h3_d4_outsite_C1024_K16_s0/state.pt" ] && [ -f "$ROOT/runs/$POP/nat_h3a_outsite_C1024_K16_s0/state.pt" ]; then
  $PY -u regret.py --pop "$ROOT/runs/$POP" \
    --run "$ROOT/runs/$POP/nat_h3_d4_outsite_C1024_K16_s0" \
    --joint "$ROOT/runs/$POP/nat_h3a_outsite_C1024_K16_s0" \
    --out "$ROOT/runs/$POP/nat_h3_d4_outsite_C1024_K16_s0/regret.json" > "$ROOT/runs/$POP/nat_h3_d4_outsite_C1024_K16_s0/regret.log" 2>&1
fi

COMPLETED=()
FAILED=()
for name in "${NAMES[@]}"; do
  echo "=== $name"
  if [ -f "$ROOT/runs/$POP/$name/eval_confirmation.log" ]; then
    grep -E "^health|^labels|^rules|^Q1|^  [a-z_0-9]+ +[A-Z0-9_]+: used" "$ROOT/runs/$POP/$name/eval_confirmation.log" | cut -c1-600 || true
  fi
  if [ -f "$ROOT/runs/$POP/$name/summary_confirmation.json" ]; then
    COMPLETED+=("$name")
  else
    FAILED+=("$name")
    echo "WARNING: $name missing summary_confirmation.json"
  fi
done

mkdir -p "$ROOT/runs/$POP/checks"
CMP_RUNS=""
for b in ${BASELINES//,/ }; do
  if [ -f "$ROOT/runs/$POP/$b/summary_confirmation.json" ]; then
    CMP_RUNS+="${CMP_RUNS:+,}$b"
  fi
done
for name in "${COMPLETED[@]}"; do
  CMP_RUNS+="${CMP_RUNS:+,}$name"
done

if [ -n "$CMP_RUNS" ]; then
  OUT_JSON="$ROOT/runs/$POP/checks/compare_nat_h3_${SLURM_JOB_ID:-local}.json"
  $PY -u compare_amortization.py --pop "$ROOT/runs/$POP" --runs "$CMP_RUNS" --split confirmation --out "$OUT_JSON"
fi

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "ERROR: failed arms: ${FAILED[*]}"
  exit 1
fi
