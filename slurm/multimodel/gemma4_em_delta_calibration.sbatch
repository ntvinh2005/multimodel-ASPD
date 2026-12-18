#!/bin/bash
#SBATCH --job-name=aspd-g4em-calibration
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-calibration-%j.out
set -euo pipefail
test "$#" -eq 5
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
artifacts="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
export PYTHONPATH="$artifacts/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.gemma4_em_delta_calibration \
  --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml --assets "$artifacts" \
  --population "$3" --native-receipt "$4" --window-receipt "$5" \
  --output "$artifacts/delta-calibration-${SLURM_JOB_ID:?}.json"
