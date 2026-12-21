#!/bin/bash
#SBATCH --job-name=llama-em-screen
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=44G
#SBATCH --time=00:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/llama-em-screen-%j.out

set -euo pipefail
umask 077
test "$#" -eq 1
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
runtime="$root/repo/.codex_runtime/experiment-e-gemma4-em-assets/runtime"
assets="$root/repo/.codex_runtime/llama-four-em-assets"
upstream="$root/repo/.codex_runtime/turner-em-upstream"
out="$root/work/out/multimodel/llama-four-em-screen/job_${SLURM_JOB_ID:?}"
deadline=$(( $(date +%s) + 1750 ))
if [[ "${SLURM_JOB_END_TIME:-}" =~ ^[0-9]+$ ]] && (( SLURM_JOB_END_TIME - 25 < deadline )); then
    deadline=$(( SLURM_JOB_END_TIME - 25 ))
fi
install -d -m 700 "$(dirname "$out")"
mkdir -m 700 "$out"
export PYTHONPATH="$runtime:$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
export ASPD_SCREEN_COMMIT="$1"
exec "$root/repo/.venv/bin/python" -m aspd.multimodel.cli.llama_em_screen \
    --config configs/multimodel/llama_four_em_screen.json --assets "$assets" \
    --upstream "$upstream" --output "$out" --deadline "$deadline"
