#!/bin/bash
#SBATCH --job-name=toy-h3-outsite
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Hypothesis 3 / Takeaway 4 (Output-Grounded 4-Site Scaling + Union-K RMS vs Per-Model-K Sub-Gating):
# Runs 4 controlled arms in SPECS in parallel on ONE B200 GPU via CUDA MPS:
#   1. h3_a_outsite_C1024_K16_s0       : four_site_out + staged + shared gate (C=1024, K=16)
#   2. h3_b_outsite_C2048_K32_s0       : four_site_out + staged + shared gate (C=2048, K=32)
#   3. h3_c_outsite_unionrms_C1024_K24_s0 : four_site_out + staged + subgate_rms (C=1024, union K=24, ratio=0.5)
#   4. h3_d_outsite_permodel_C1024_K16_s0 : four_site_out + staged + subgate_permodel (C=1024, K_pool=32 -> K_model=16)
# Writes immediate confirmation FVU/health/labels/replaced-acc + sharing.json first (--skip-use), then runs full use eval,
# and writes compare_amortization.py against BASELINES.
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=${POP:-hop_v1}
CODE=${CODE:-$ROOT/runs/_code/h3_outsite_1221_hop_v1}
DEFAULT_BASELINES="joint_staged_s0,h1_a3_premid_K16_s0,joint_staged_C2048_K32_s0,h2_b_outsite_s0"
BASELINES=${BASELINES:-$DEFAULT_BASELINES}

DEFAULT_SPECS="h3_a_outsite_C1024_K16_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged --C 1024 --K 16"
DEFAULT_SPECS+=";h3_b_outsite_C2048_K32_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged --C 2048 --K 32"
DEFAULT_SPECS+=";h3_c_outsite_unionrms_C1024_K24_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged --C 1024 --K 24 --gate-mode subgate_rms --subgate-ratio 0.5"
DEFAULT_SPECS+=";h3_d_outsite_permodel_C1024_K16_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged --C 1024 --K 16 --gate-mode subgate_permodel --subgate-pool-mult 2.0"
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

# Pre-flight: 2 steps of every phase + validation eval at full size to verify GPU memory fit in ~1-2 min.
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
    && echo "$name training finished" || echo "$name training FAILED" ) &
done
wait
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi

# Evaluate sequentially on the full GPU so large C / per-model code tensors never contend for VRAM.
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

COMPLETED=()
FAILED=()
for name in "${NAMES[@]}"; do
  echo "=== $name"
  if [ -f "$ROOT/runs/$POP/$name/eval_confirmation.log" ]; then
    grep -E "^health|^labels|^rules|^Q1|^  [a-z_0-9]+ +[A-Z0-9]+: used" "$ROOT/runs/$POP/$name/eval_confirmation.log" | cut -c1-600 || true
  elif [ -f "$ROOT/runs/$POP/$name/eval_confirmation_fast.log" ]; then
    grep -E "^health|^labels|^rules" "$ROOT/runs/$POP/$name/eval_confirmation_fast.log" | cut -c1-600 || true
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
  OUT_JSON="$ROOT/runs/$POP/checks/compare_h3_${SLURM_JOB_ID:-local}.json"
  $PY -u compare_amortization.py --pop "$ROOT/runs/$POP" --runs "$CMP_RUNS" --split confirmation --out "$OUT_JSON"
fi

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "ERROR: failed arms: ${FAILED[*]}"
  exit 1
fi
