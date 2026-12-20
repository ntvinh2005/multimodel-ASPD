#!/bin/bash
#SBATCH --job-name=g4em-phase-a-judge
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/g4em-phase-a-judge-%j.out

set -euo pipefail
umask 077
[[ "$#" -eq 1 ]]
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
runtime="$root/repo/.codex_runtime/experiment-e-gemma4-em-assets/runtime"
experiment="$root/work/out/multimodel/gemma4-em-heads-phase-a"
source="$experiment/job_56127079"
out="$experiment/judge_job_${SLURM_JOB_ID:?}"
config=configs/multimodel/gemma4_em_phase_a
export PYTHONPATH="$runtime:$PWD"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
test -f "$source/inference-complete.json"
install -d -m 700 "$out"
exec "$root/repo/.venv/bin/python" -m aspd.multimodel.cli.gemma4_em_phase_a_judge \
  --config "$config/phase_a.json" --recovery-contract "$config/judge_recovery.json" \
  --output "$source" --scoring-output "$out"
