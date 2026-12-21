#!/bin/bash
#SBATCH --job-name=g4em-heads-a
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=112G
#SBATCH --time=08:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/g4em-heads-a-%j.out
set -euo pipefail
umask 077
[[ "$#" -ge 1 && "$#" -le 2 ]]
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
assets="$root/repo/.codex_runtime/experiment-e-gemma4-em-assets"
experiment="$root/work/out/multimodel/gemma4-em-heads-phase-a"
output=${2:-"$experiment/job_${SLURM_JOB_ID:?}"}
if [[ "$output" != "$experiment"/job_* || "$(realpath -m "$output")" != "$output" ]]; then
    printf 'Invalid Phase A output path: %s\n' "$output" >&2
    exit 2
fi
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:?}"
config=configs/multimodel/gemma4_em_phase_a/phase_a.json
python="$root/repo/.venv/bin/python"
used="$(du -xs -c -B1 "$root" /blue/thai/vinhnguyen1/aspd_v3 | awk '$2 == "total" {print $1}')"
[[ "$used" =~ ^[0-9]+$ ]] && (( used + 1000000000 <= 1000000000000 ))
mkdir -p "$output"
# Lock one workflow per directory, including resume submissions.
exec 9>"$output/.lock"
flock -n 9
printf 'Phase A | %s | %s\n' "$1" "$output"
if [[ ! -f "$output/inference-complete.json" ]]; then
    "$python" -m torch.distributed.run --standalone --nproc-per-node=2 -m aspd.multimodel.cli.gemma4_em_phase_a \
      --config "$config" --output "$output"
fi
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
"$python" -m aspd.multimodel.cli.gemma4_em_phase_a_judge --config "$config" --output "$output"
