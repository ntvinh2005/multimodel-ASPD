#!/bin/bash
#SBATCH --job-name=aspd-g4em-pack-parity
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=00:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-pack-parity-%j.out
set -euo pipefail
test "$#" -eq 2
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
assets="$(realpath -e "$2")"
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root=/blue/thai/share/multimodel-ASPD
exec "$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.gemma4_em_delta_calibration \
  --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml --assets "$assets" \
  --population "$assets/calibration-population/population.json" \
  --native-receipt "$assets/native-qualification-55821484.json" \
  --window-receipt "$assets/native-window-55821603.json" \
  --initial-geometry "$assets/delta-calibration-55823758.json" --centered-packer-canary \
  --output "$assets/centered-packer-canary-${SLURM_JOB_ID:?}.json"
