#!/usr/bin/env bash
#SBATCH --job-name=aspd-d-10m
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-d-10m-%j.out
set -euo pipefail

test "$#" -eq 5 || test "$#" -eq 6
reviewed_sha="$1"
config="$(realpath -e -- "$2")"
static="$(realpath -e -- "$3")"
scope="$(realpath -e -- "$4")"
scope_sha="$5"
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment D worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"

root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${root}/repo/.venv/bin/python"
torchrun="${root}/repo/.venv/bin/torchrun"
base="${root}/work/out/multimodel/aspd_v3/experiment-d/training/job_${SLURM_JOB_ID}"
workflow="${base}_evidence"
bind=("${python}" -m aspd.multimodel.cli.experiment_d_stage --config "${config}"
      --static "${static}" --scope "${scope}" --scope-sha256 "${scope_sha}" --git-sha "${reviewed_sha}")
train=("${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.train_aspd_v3_2b
       --config "${config}" --strategy model_owned)
evaluate=("${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.evaluate_experiment_c_pilot
          --config "${config}" --static "${static}")

run_stage() {
    local mode="$1" steps="$2" run_dir="$3" resume_path="$4"
    shift 4
    local evidence_dir="${workflow}/step-${steps}"
    local resume=()
    if [[ -n "${resume_path}" ]]; then
        resume=(--resume-checkpoint "${resume_path}")
    fi
    "${bind[@]}" --steps "${steps}" --output "${evidence_dir}" "$@"
    "${train[@]}" --mode "${mode}" --max-steps "${steps}" --run-dir "${run_dir}" \
        --experiment-c-evidence "${evidence_dir}/evidence.json" \
        --experiment-c-authorization "${evidence_dir}/authorization.json" "${resume[@]}"
}

preflight="${base}_4"
bounded="${base}_500"
pilot="${base}_1221"
early_auxk="${workflow}/auxk_4.json"
natural_auxk="${workflow}/auxk_500.json"

if [[ "$#" -eq 6 ]]; then
    # Use the original measured report when publication of its conventional alias failed.
    preflight_report="$(realpath -e -- "$6")"
    preflight_checkpoint="$("${python}" - "${preflight_report}" "${scope}" "${scope_sha}" "${reviewed_sha}" <<'PY'
import json
import sys
from pathlib import Path

from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c_admission import require_reviewed_ancestor, validate_preflight_report

report_path, scope_path = map(Path, sys.argv[1:3])
scope_sha, execution_sha = sys.argv[3:5]
if sha256(scope_path) != scope_sha:
    raise PermissionError("Pilot scope digest changed")
scope = json.loads(scope_path.read_bytes())
if scope.get("recovery_preflight_report_sha256") != sha256(report_path):
    raise PermissionError("Recovery preflight report differs from the bound pilot scope")
report = json.loads(report_path.read_bytes())
validate_preflight_report(report)
require_reviewed_ancestor(report["git_sha"], execution_sha)
print(report["checkpoint_path"])
PY
)"
else
    run_stage preflight 4 "${preflight}" ""
    preflight_report="${preflight}/preflight_report.json"
    preflight_checkpoint="${preflight}/checkpoints/step-000000004"
fi
"${evaluate[@]}" --training-report "${preflight_report}" \
    --output "${early_auxk}" --early-auxk-canary
run_stage pilot 500 "${bounded}" "${preflight_checkpoint}" \
    --predecessor "${preflight_report}" --auxk-canary "${early_auxk}"
"${evaluate[@]}" --training-report "${bounded}/benchmark_report.json" \
    --output "${natural_auxk}" --auxk-backend-canary
run_stage pilot 1221 "${pilot}" "${bounded}/checkpoints/step-000000500" \
    --predecessor "${bounded}/benchmark_report.json" --auxk-canary "${natural_auxk}" \
    --original-preflight "${preflight_report}" --early-auxk-canary "${early_auxk}"
"${evaluate[@]}" --training-report "${pilot}/benchmark_report.json" \
    --output "${workflow}/validation_1221.json"
