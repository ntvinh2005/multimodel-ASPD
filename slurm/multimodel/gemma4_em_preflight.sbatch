#!/bin/bash
#SBATCH --job-name=aspd-g4em-native
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-native-%j.out
set -euo pipefail
test "$#" -eq 2
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
artifacts="$(realpath -e "$2")"
test -f "$artifacts/source-verification.json"
root=/blue/thai/share/multimodel-ASPD
export PYTHONPATH="$artifacts/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
exec "$root/repo/.venv/bin/python" -m aspd.multimodel.cli.gemma4_em_preflight \
  --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml \
  --population configs/multimodel/aspd_v3/experiment_e_gemma4_em_heldout.json \
  --assets "$artifacts" --output "$artifacts/native-qualification-${SLURM_JOB_ID:?}.json"
