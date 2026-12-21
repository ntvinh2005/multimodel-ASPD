#!/bin/bash
#SBATCH --job-name=aspd-g4em-uab100-eval
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=01:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-uab100-eval-%j.out
set -euo pipefail

[[ "$#" == 2 ]]
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
assets="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
training="$root/work/out/multimodel/aspd_v3/experiment-e/training/job_56156867_pilot"
review="$assets/uab-admission-56156867"
output="$assets/uab-heldout-100m-eval-${SLURM_JOB_ID:?}.json"
test ! -e "$output"
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The evaluator restores model weights only and uses four fixed validation pools.
exec "$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
    -m aspd.multimodel.cli.evaluate_gemma4_em_pilot \
    --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml --assets "$assets" \
    --evidence "$review/evidence.json" --pilot-report "$training/benchmark_report.json" \
    --population "$assets/pilot-heldout-population-v2/population.json" --output "$output"
