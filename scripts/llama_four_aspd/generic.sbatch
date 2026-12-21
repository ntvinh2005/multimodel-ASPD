#!/usr/bin/env bash
#SBATCH --job-name=llama-four-aspd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
set -euo pipefail
exec bash scripts/llama_four_aspd/launch.sh "$@"
