#!/bin/bash
#SBATCH --job-name=aspd-g4em-da0
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@1080
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-da0-%j.out
set -euo pipefail
if [[ "$#" -ne 2 && ! ( "$#" -eq 3 && "$3" == "--reuse-55861192-preflight" ) && \
      ! ( "$#" -eq 4 && "$3" == "--centered-packer-canary" ) ]]; then
  exit 2
fi
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
commit="$1"
assets="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
config=configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml
input="$assets/preflight-admission-1797567469/evidence.json"
population="$assets/calibration-population/population.json"
base="$root/work/out/multimodel/aspd_v3/experiment-e/training/job_${SLURM_JOB_ID:?}"
review="$assets/da0-admission-${SLURM_JOB_ID}"
mkdir "$review"
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python="$root/repo/.venv/bin/python"
torchrun=("$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2)
centered=()
if [[ "${3:-}" == "--centered-packer-canary" ]]; then
  centered=(--centered-packer-canary "$(realpath -e "$4")")
fi
stage() {
  local mode="$1" steps="$2" target="${base}_$1" status
  shift 2
  export ASPD_STOP_REQUEST_FILE="$target/STOP_REQUESTED"
  trap 'if [[ -d "$target" ]]; then touch "$ASPD_STOP_REQUEST_FILE"; fi' USR1
  "${torchrun[@]}" -m aspd.multimodel.cli.train_aspd_v3_2b --mode "$mode" \
    --strategy model_owned --config "$config" --local-files-only --max-steps "$steps" \
    --run-dir "$target" --experiment-e-assets "$assets" --experiment-e-evidence "$review/$mode/evidence.json" \
    --experiment-e-contract "$review/$mode/contract.json" "$@" &
  local worker=$!
  while true; do
    if wait "$worker"; then
      return 0
    else
      status=$?
      if (( status != 138 )); then return "$status"; fi
    fi
  done
}

if [[ "${3:-}" == "--reuse-55861192-preflight" ]]; then
  report="$root/work/out/multimodel/aspd_v3/experiment-e/training/job_55861192_preflight/preflight_report.json"
  preflight_evidence="$assets/da0-admission-55861192/preflight/evidence.json"
else
  if (( ${#centered[@]} == 0 )); then
    "${torchrun[@]}" -m aspd.multimodel.cli.gemma4_em_delta_calibration --config "$config" --assets "$assets" \
      --population "$population" --native-receipt "$assets/native-qualification-55821484.json" \
      --window-receipt "$assets/native-window-55821603.json" \
      --initial-geometry "$assets/delta-calibration-55823758.json" --output "$review/initial-geometry.json"
  fi

  "$python" -m aspd.multimodel.cli.prepare_gemma4_em_baseline --assets "$assets" --input "$input" \
    --git-sha "$commit" --stage preflight --run-dir "${base}_preflight" --output "$review/preflight" "${centered[@]}"
  stage preflight 4
  report="${base}_preflight/preflight_report.json"
  preflight_evidence="$review/preflight/evidence.json"
fi
auxk="$review/auxk-canary.json"
"${torchrun[@]}" -m aspd.multimodel.cli.evaluate_gemma4_em_pilot --config "$config" --assets "$assets" \
  --evidence "$preflight_evidence" --training-report "$report" --population "$population" \
  --early-auxk-canary --output "$auxk"

resume="$("$python" -m aspd.multimodel.cli.prepare_gemma4_em_baseline --assets "$assets" --input "$input" \
  --git-sha "$commit" --stage pilot --run-dir "${base}_pilot" --output "$review/pilot" \
  --preflight-report "$report" --auxk-canary "$auxk" "${centered[@]}")"
stage pilot 513 --resume-checkpoint "$resume"

if (( ${#centered[@]} > 0 )); then
  "${torchrun[@]}" -m aspd.multimodel.cli.evaluate_gemma4_em_pilot --config "$config" --assets "$assets" \
    --evidence "$review/pilot/evidence.json" --pilot-report "${base}_pilot/benchmark_report.json" \
    --population "$assets/pilot-heldout-population-v2/population.json" --output "$review/pilot-heldout.json"
fi
