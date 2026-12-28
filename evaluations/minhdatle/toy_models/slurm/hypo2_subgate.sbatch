#!/bin/bash
#SBATCH --job-name=toy-h2-subgate
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Hypothesis 2 (Internal-to-Activation Grounding) + Group-BatchTopK Per-Model Sub-Gating:
# Runs 4 controlled arms in SPECS in parallel on ONE B200 GPU via CUDA MPS:
#   1. h2_a_ste_s0      : 4-site + together schedule + STE internal->encoder gradient (0.25)
#   2. h2_b_outsite_s0  : output-projected 4-site (PRE, ATTN_WRITE, MLP_IN, MLP_WRITE) eliminating ker(W_down)
#   3. h2_c_subgate_s0  : 4-site + staged + one shared dictionary with Group-BatchTopK per-model sub-gating (r=0.5)
#   4. h2_d_combined_s0 : four_site_out + together + STE internal->encoder gradient (0.25) + subgate_max (r=0.5)
# Evaluates each arm (validation + confirmation), runs night_sharing.py, and writes compare_amortization.py against BASELINES.
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=${POP:-hop_v1}
CODE=${CODE:-$ROOT/runs/_code/h2_subgate_1220_hop_v1}
DEFAULT_BASELINES="joint_staged_s0,h1_a1_foursite_s0,h1_a3_premid_K16_s0"
BASELINES=${BASELINES:-$DEFAULT_BASELINES}

DEFAULT_SPECS="h2_a_ste_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site --schedule together --int-grad-weight 0.25"
DEFAULT_SPECS+=";h2_b_outsite_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule staged"
DEFAULT_SPECS+=";h2_c_subgate_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site --schedule staged --gate-mode subgate_max --subgate-ratio 0.5"
DEFAULT_SPECS+=";h2_d_combined_s0:--s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site_out --schedule together --int-grad-weight 0.25 --gate-mode subgate_max --subgate-ratio 0.5"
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
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split validation --skip-use > "$out/eval_validation.log" 2>&1 \
    && $PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1 \
    && $PY -u night_sharing.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation --out "$out/sharing.json" > "$out/sharing.log" 2>&1 \
    && echo "$name finished" || echo "$name FAILED" ) &
done
wait
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi

COMPLETED=()
FAILED=()
for name in "${NAMES[@]}"; do
  echo "=== $name"
  if [ -f "$ROOT/runs/$POP/$name/eval_confirmation.log" ]; then
    grep -E "^health|^labels|^rules|^Q1|^  [a-z_0-9]+ +[A-Z0-9]+: used" "$ROOT/runs/$POP/$name/eval_confirmation.log" | cut -c1-600 || true
  fi
  if [ -f "$ROOT/runs/$POP/$name/summary_confirmation.json" ]; then
    COMPLETED+=("$name")
  else
    FAILED+=("$name")
    echo "WARNING: $name missing summary_confirmation.json"
  fi
done

NEW_CSV=$(IFS=,; echo "${COMPLETED[*]}")
ALL_RUNS="${BASELINES}${NEW_CSV:+${BASELINES:+,}$NEW_CSV}"
mkdir -p "$ROOT/runs/$POP/checks"
if [ -n "$ALL_RUNS" ]; then
  $PY -u compare_amortization.py --pop "$ROOT/runs/$POP" --runs "$ALL_RUNS" --split confirmation \
    --out "$ROOT/runs/$POP/checks/compare_h2_${SLURM_JOB_ID:-local}.json"
fi
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "ERROR: failed arms: ${FAILED[*]}"
  exit 1
fi
