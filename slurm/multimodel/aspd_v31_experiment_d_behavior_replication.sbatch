#!/usr/bin/env bash
#SBATCH --job-name=aspd-d-native-repl
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-d-native-repl-%j.out
set -euo pipefail

test "$#" -eq 7
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum --check "$7"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.experiment_d_behavior_replication \
    --config "$1" --gemma "$2" --meditron "$3" --benchmarks "$4" --prior "$5" --output "$6"
