#!/usr/bin/env bash
#SBATCH --job-name=aspd-delta-eval
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-delta-eval-%j.out
set -euo pipefail
test "$#" -eq 4
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Delta-ASPD worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.delta_aspd_evaluate \
  --config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml \
  --evidence "$2" --training-report "$3" --output "$4"
