#!/bin/bash
#SBATCH --job-name=toy-h1-a12
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models/logs/%x-%j.err
# Queued after job 56149118 (strictly 1 GPU at a time): runs the 4th Hypothesis-1 arm (h1_a12_foursite_flatten_s0,
# which hit peak VRAM when all 4 processes allocated step 0 simultaneously in 56149118) with per-site backward
# memory release and expandable_segments, then prints the complete 4-arm + 3-baseline comparison table.
set -euo pipefail
ROOT=/blue/thai/share/multimodel-ASPD/evaluations/minhdatle/toy_models
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
POP=hop_v1
CODE="$ROOT/runs/_code/h1_amort_1220_hop_v1_part2"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$CODE"
echo "CODE=$CODE POP=$POP"
sha256sum data.py model.py pipeline.py evaluate.py regret.py night_sharing.py compare_amortization.py
nvidia-smi --query-gpu=name,memory.total --format=csv

name="h1_a12_foursite_flatten_s0"
out="$ROOT/runs/$POP/$name"
rm -rf "$out"
mkdir -p "$out"

$PY -u pipeline.py --pop "$ROOT/runs/$POP" --out "$out" \
  --s0 1,2,3,4,5,6,7,8,9,10 --seed 0 --site-mode four_site --readout flatten > "$out/pipeline.log" 2>&1
$PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split validation --skip-use > "$out/eval_validation.log" 2>&1
$PY -u evaluate.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation > "$out/eval_confirmation.log" 2>&1
$PY -u night_sharing.py --pop "$ROOT/runs/$POP" --run "$out" --split confirmation --out "$out/sharing.json" > "$out/sharing.log" 2>&1
echo "$name finished"

echo "=== $name"
grep -E "^health|^labels|^rules|^Q1|^  [a-z_0-9]+ +[A-Z0-9]+: used" "$out/eval_confirmation.log" | cut -c1-600 || true

ALL_RUNS="joint_staged_s0,joint_staged_C2048_K8_s0,joint_staged_C2048_K32_s0,h1_a1_foursite_s0,h1_a2_flatten_s0,h1_a12_foursite_flatten_s0,h1_a3_premid_K16_s0"
mkdir -p "$ROOT/runs/$POP/checks"
$PY -u compare_amortization.py --pop "$ROOT/runs/$POP" --runs "$ALL_RUNS" --split confirmation \
  --out "$ROOT/runs/$POP/checks/compare_h1_full_${SLURM_JOB_ID:-local}.json"
