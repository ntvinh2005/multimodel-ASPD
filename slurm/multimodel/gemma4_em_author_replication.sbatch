#!/bin/bash
#SBATCH --job-name=g4em-author-eval
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=56G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/g4em-author-eval-%j.out

set -euo pipefail
umask 077
[[ "$#" -eq 1 ]]
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
runtime="$root/repo/.codex_runtime/experiment-e-gemma4-em-assets/runtime"
uab_admission="$(dirname "$runtime")/uab-admission-56156867/initial-storage.json"
phase_a="$root/work/out/multimodel/gemma4-em-heads-phase-a"
upstream="$root/repo/.codex_runtime/zero-shot-realignment-upstream"
out="$root/work/out/multimodel/gemma4-em-author-replication/job_${SLURM_JOB_ID:?}"
used="$(du -xs -c -B1 "$root" /blue/thai/vinhnguyen1/aspd_v3 | awk '$2 == "total" {print $1}')"
[[ "$used" =~ ^[0-9]+$ ]] && (( used + 2000000000 <= 1000000000000 ))
python="$root/repo/.venv/bin/python"
uab_peak="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["project_peak_bytes"])' "$uab_admission")"
[[ "$uab_peak" =~ ^[0-9]+$ ]] && (( uab_peak + 2000000000 <= 1000000000000 ))
export PYTHONPATH="$runtime:$PWD"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
export CUBLAS_WORKSPACE_CONFIG=:4096:8 ASPD_EVAL_COMMIT="$1"
install -d -m 700 "$(dirname "$out")"
mkdir -m 700 "$out"
exec "$python" -m aspd.multimodel.cli.gemma4_em_author_replication \
  --config configs/multimodel/gemma4_em_phase_a/author_behavior_replication.json --upstream "$upstream" \
  --old-generation "$phase_a/job_56127079" --old-scores "$phase_a/judge_job_56168518/behavior-report.json" \
  --output "$out"
