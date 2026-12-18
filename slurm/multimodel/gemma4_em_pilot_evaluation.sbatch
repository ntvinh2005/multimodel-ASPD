#!/bin/bash
#SBATCH --job-name=aspd-g4em-heldout
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-heldout-%j.out
set -euo pipefail
test "$#" -eq 5 || test "$#" -eq 6
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
artifacts="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
extra=()
output=pilot-heldout
if [[ "$#" -eq 6 ]]; then
  test "$6" = "--early-auxk-canary"
  extra+=("$6")
  output=auxk-canary
fi
export PYTHONPATH="$artifacts/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.evaluate_gemma4_em_pilot \
  --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml --assets "$artifacts" \
  --evidence "$3" --training-report "$4" --population "$5" \
  --output "$artifacts/$output-${SLURM_JOB_ID:?}.json" "${extra[@]}"
