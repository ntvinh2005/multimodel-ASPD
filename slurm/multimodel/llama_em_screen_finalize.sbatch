#!/bin/bash
#SBATCH --job-name=llama-em-screen-review
#SBATCH --account=thai
#SBATCH --qos=thai-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:03:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/llama-em-screen-review-%j.out

set -euo pipefail
umask 077
test "$#" -eq 3
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
[[ "$2" =~ ^[0-9]+$ ]]
root=/blue/thai/share/multimodel-ASPD
out="$root/work/out/multimodel/llama-four-em-screen"
export PYTHONPATH="$root/repo/.codex_runtime/experiment-e-gemma4-em-assets/runtime:$PWD" OMP_NUM_THREADS=1
exec "$root/repo/.venv/bin/python" -m aspd.multimodel.cli.review_llama_em_screen \
  --config configs/multimodel/llama_four_em_screen.json --run "$out/job_$2" --job "$2" \
  --execution-commit "$3" --output "$out/review_${SLURM_JOB_ID:?}.json"
