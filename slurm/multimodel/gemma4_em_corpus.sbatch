#!/bin/bash
#SBATCH --job-name=aspd-g4em-corpus
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-corpus-%j.out
set -euo pipefail
test "$#" -eq 3
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
assets="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
exec "$root/repo/.venv/bin/python" -m aspd.multimodel.cli.prepare_gemma4_em_corpus \
  --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml --assets "$assets" \
  --heldout configs/multimodel/aspd_v3/experiment_e_gemma4_em_heldout.json \
  --parent "$3" --output "$assets/corpus-pilot-${SLURM_JOB_ID:?}"
