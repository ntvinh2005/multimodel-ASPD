#!/bin/bash
#SBATCH --job-name=aspd-g4em-uab100r
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=14:00:00
#SBATCH --signal=B:USR1@1080
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-uab100r-%j.out
set -euo pipefail
[[ "$#" == 2 ]]
cd "${SLURM_SUBMIT_DIR:?}"
commit="$1"
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
assets="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
config=configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml
training="$root/work/out/multimodel/aspd_v3/experiment-e/training"
target="$training/job_${SLURM_JOB_ID:?}_pilot"
review="$assets/uab-admission-$SLURM_JOB_ID"
source_checkpoint="$training/job_56099551_pilot/checkpoints/step-000006104"
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ASPD_STOP_REQUEST_FILE="$target/STOP_REQUESTED"
trap 'if [[ -d "$target" ]]; then touch "$ASPD_STOP_REQUEST_FILE"; fi' USR1

python="$root/repo/.venv/bin/python"
torchrun=("$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2)
"$python" -m aspd.multimodel.cli.prepare_gemma4_staged --arm DA3_UAB --uab-100m --uab-resume --assets "$assets" \
  --config "$config" --input "$assets/preflight-admission-1797567469/evidence.json" \
  --git-sha "$commit" --run-dir "$target" --output "$review" \
  --control-sparse-match "$training/job_559792651_pilot/matched-heldout.json" \
  --control-exposure-match "$assets/staged-admission-55979265/DA3_CENTERED/heldout.json" \
  --previous-staged "$assets/staged-admission-55979265/DA3_STAGED/heldout.json"

"${torchrun[@]}" -m aspd.multimodel.cli.train_aspd_v3_2b --mode pilot \
  --strategy model_owned --config "$config" --local-files-only --max-steps 12208 \
  --run-dir "$target" --experiment-e-assets "$assets" --experiment-e-evidence "$review/evidence.json" \
  --experiment-e-contract "$review/contract.json" --resume-checkpoint "$source_checkpoint" &
worker=$!
while true; do
  if wait "$worker"; then break; else status=$?; fi
  if (( status != 138 )); then exit "$status"; fi
done
if [[ ! -f "$target/benchmark_report.json" ]]; then
  printf 'UAB run stopped before its 100M terminal checkpoint. Preserved records under %s\n' "$target"
  exit 1
fi
"${torchrun[@]}" -m aspd.multimodel.cli.evaluate_gemma4_em_pilot --config "$config" --assets "$assets" \
  --evidence "$review/evidence.json" --pilot-report "$target/benchmark_report.json" \
  --population "$assets/pilot-heldout-population-v2/population.json" --output "$review/heldout.json"
