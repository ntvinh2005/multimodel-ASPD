#!/bin/bash
#SBATCH --job-name=aspd-g4em-staged
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=05:00:00
#SBATCH --signal=B:USR1@1080
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-staged-%j.out
set -euo pipefail
[[ "$#" == 2 ]]
cd "${SLURM_SUBMIT_DIR:?}"
commit="$1"
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
assets="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
config=configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml
input="$assets/preflight-admission-1797567469/evidence.json"
review="$assets/staged-admission-${SLURM_JOB_ID:?}"
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python="$root/repo/.venv/bin/python"
torchrun=("$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2)
run_arm() {
  local arm="$1" evidence="$review/$1" phase="${2:?}"
  local target="$root/work/out/multimodel/aspd_v3/experiment-e/training/job_${phase}_pilot"
  local steps=513
  local control_refs=()
  if [[ "$arm" == DA3_STAGED ]]; then
    steps=641
    control_refs=(
      --control-sparse-match "$root/work/out/multimodel/aspd_v3/experiment-e/training/job_${SLURM_JOB_ID}1_pilot/matched-heldout.json"
      --control-exposure-match "$review/DA3_CENTERED/heldout.json"
    )
  fi
  export ASPD_STOP_REQUEST_FILE="$target/STOP_REQUESTED"
  "$python" -m aspd.multimodel.cli.prepare_gemma4_staged --arm "$arm" --assets "$assets" \
    --config "$config" --input "$input" --git-sha "$commit" --run-dir "$target" \
    --centered "$assets/centered-packer-canary-55924879.json" --output "$evidence" "${control_refs[@]}"
  local worker status
  "${torchrun[@]}" -m aspd.multimodel.cli.train_aspd_v3_2b --mode pilot \
    --strategy model_owned --config "$config" --local-files-only --max-steps "$steps" \
    --run-dir "$target" --experiment-e-assets "$assets" --experiment-e-evidence "$evidence/evidence.json" \
    --experiment-e-contract "$evidence/contract.json" &
  worker=$!
  while true; do
    if wait "$worker"; then break; else status=$?; fi
    if (( status != 138 )); then return "$status"; fi
  done
  "${torchrun[@]}" -m aspd.multimodel.cli.evaluate_gemma4_em_pilot --config "$config" --assets "$assets" \
    --evidence "$evidence/evidence.json" --pilot-report "$target/benchmark_report.json" \
    --population "$assets/pilot-heldout-population-v2/population.json" --output "$evidence/heldout.json"
}
trap 'if [[ -n "${ASPD_STOP_REQUEST_FILE:-}" && -d "${ASPD_STOP_REQUEST_FILE%/*}" ]]; then touch "$ASPD_STOP_REQUEST_FILE"; fi' USR1
run_arm DA3_CENTERED "${SLURM_JOB_ID}1"
run_arm DA3_STAGED "${SLURM_JOB_ID}2"
