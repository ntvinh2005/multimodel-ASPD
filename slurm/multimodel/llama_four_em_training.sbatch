#!/bin/bash
#SBATCH --job-name=llama-four-aspd
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --gres=gpu:b200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=224G
#SBATCH --time=01:00:00

# This template is deliberately preparation-only. It can be run locally without sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
root=/blue/thai/share/multimodel-ASPD
export PYTHONPATH="$root/repo/.codex_runtime/experiment-e-gemma4-em-assets/runtime:$PWD"
"$root/repo/.venv/bin/python" -m aspd.multimodel.cli.prepare_llama_four_em \
  --config configs/multimodel/aspd_v3/llama_four_em_preparation.json \
  --sources configs/multimodel/llama_four_em_screen.json
printf '%s\n' 'Training entry point is blocked pending integrated four-rank preflight and exact authorization.' >&2
exit 2
