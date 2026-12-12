#!/usr/bin/env bash
#SBATCH --job-name=aspd-delta-calibration
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-delta-calibration-%j.out
set -euo pipefail
test "$#" -eq 1
cd "${SLURM_SUBMIT_DIR:?Submit from the Delta-ASPD worktree}"
sha256sum --check "$1"
module load conda
root=/blue/thai/share/multimodel-ASPD
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
artifacts="${root}/repo/.codex_runtime/experiment-d-artifacts/v1"
report="${root}/work/out/multimodel/aspd_v3/experiment-d/training/job_55342783_1221/benchmark_report.json"
out="${root}/repo/.codex_runtime/delta-aspd/calibration-${SLURM_JOB_ID}"
mkdir -p "$out"
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.delta_aspd_preflight \
  --config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml \
  --static "${artifacts}/static-pilot.json" --pilot-report "$report" --output "${out}/calibration.json"
