#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-500
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-500-%j.out
set -euo pipefail

test "$#" -eq 3
reviewed_sha="$1"
authorization="$(realpath -e -- "$2")"
static="$(realpath -e -- "$3")"
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1
python="${root}/repo/.venv/bin/python"
torchrun="${root}/repo/.venv/bin/torchrun"
config="${EXPERIMENT_C_CONFIG:-configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml}"
workflow="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/training/job_${SLURM_JOB_ID}"
preflight_steps="$("${python}" -c '
import json, sys
with open(sys.argv[1]) as file:
    approval = json.load(file)
steps = approval.get("preflight_optimizer_steps")
if (approval.get("schema_version") != "conditional_v1"
        or approval.get("maximum_optimizer_steps") != 500
        or type(steps) is not int or not 4 <= steps <= 20):
    raise SystemExit("An external conditional authorization for exactly 500 steps is required")
print(steps)
' "${authorization}")"
prepare=("${python}" -m aspd.multimodel.cli.experiment_c_prepare_500 --config "${config}")
train=("${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.train_aspd_v3_2b
       --config "${config}" --strategy model_owned --experiment-c-authorization "${authorization}")

"${prepare[@]}" stage-evidence --static "${static}" --output "${workflow}_preflight_evidence" \
    --steps "${preflight_steps}"
"${train[@]}" --mode preflight --max-steps "${preflight_steps}" --run-dir "${workflow}_preflight" \
    --experiment-c-evidence "${workflow}_preflight_evidence/evidence.json"

report="${workflow}_preflight/preflight_report.json"
"${prepare[@]}" stage-evidence --static "${static}" --output "${workflow}_500_evidence" \
    --steps 500 --preflight-report "${report}"
checkpoint="${workflow}_preflight/checkpoints/step-$(printf '%09d' "${preflight_steps}")"
"${train[@]}" --mode pilot --max-steps 500 --run-dir "${workflow}_500" \
    --experiment-c-evidence "${workflow}_500_evidence/evidence.json" \
    --resume-checkpoint "${checkpoint}"
"${prepare[@]}" verify-completion --report "${workflow}_500/benchmark_report.json"
