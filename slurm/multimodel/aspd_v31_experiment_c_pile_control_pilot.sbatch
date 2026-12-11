#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-pile-10m
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-pile-10m-%j.out
set -euo pipefail

test "$#" -eq 5
reviewed_sha="$1"
config="$(realpath -e -- "$2")"
static="$(realpath -e -- "$3")"
scope="$(realpath -e -- "$4")"
scope_sha="$5"
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed OLMo pilot worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"

root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="${root}/repo/.venv/bin/python"
torchrun="${root}/repo/.venv/bin/torchrun"
base="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/training/job_${SLURM_JOB_ID}"
workflow="${base}_pile_control_evidence"
prepare=("${python}" -m aspd.multimodel.cli.experiment_c_prepare_500 --config "${config}")
bind=("${python}" -m aspd.multimodel.cli.authorize_experiment_c_pile_pilot --config "${config}"
      --static "${static}" --scope "${scope}" --scope-sha256 "${scope_sha}" --git-sha "${reviewed_sha}")
train=("${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.train_aspd_v3_2b
       --config "${config}" --strategy model_owned)
evaluate=("${torchrun}" --standalone --nproc-per-node=2 -m aspd.multimodel.cli.evaluate_experiment_c_pilot
          --config "${config}" --static "${static}")

"${bind[@]}"
mkdir "${workflow}"
run_stage() {
    local mode="$1" steps="$2" run_dir="$3" resume_path="$4"
    shift 4
    local evidence_dir="${workflow}/step-${steps}"
    local resume=()
    if [[ -n "${resume_path}" ]]; then
        resume=(--resume-checkpoint "${resume_path}")
    fi
    "${prepare[@]}" stage-evidence --static "${static}" --output "${evidence_dir}" \
        --steps "${steps}" --project-storage-ceiling-bytes 1450000000000 "$@"
    "${bind[@]}" --steps "${steps}" --evidence "${evidence_dir}/evidence.json" \
        --output "${evidence_dir}/authorization.json"
    "${train[@]}" --mode "${mode}" --max-steps "${steps}" --run-dir "${run_dir}" \
        --experiment-c-evidence "${evidence_dir}/evidence.json" \
        --experiment-c-authorization "${evidence_dir}/authorization.json" "${resume[@]}"
}

preflight="${base}_pile_control_4"
bounded="${base}_pile_control_500"
pilot="${base}_pile_control_1221"
early_auxk="${workflow}/auxk_4.json"
natural_auxk="${workflow}/auxk_500.json"

run_stage preflight 4 "${preflight}" ""
"${evaluate[@]}" --training-report "${preflight}/preflight_report.json" \
    --output "${early_auxk}" --early-auxk-canary
run_stage pilot 500 "${bounded}" "${preflight}/checkpoints/step-000000004" \
    --preflight-report "${preflight}/preflight_report.json" --auxk-runtime-canary "${early_auxk}"
"${evaluate[@]}" --training-report "${bounded}/benchmark_report.json" \
    --output "${natural_auxk}" --auxk-backend-canary
run_stage pilot 1221 "${pilot}" "${bounded}/checkpoints/step-000000500" \
    --predecessor-report "${bounded}/benchmark_report.json" \
    --original-preflight "${preflight}/preflight_report.json" \
    --early-auxk-runtime-canary "${early_auxk}" --auxk-runtime-canary "${natural_auxk}"
"${evaluate[@]}" --training-report "${pilot}/benchmark_report.json" \
    --output "${workflow}/validation_1221.json"
