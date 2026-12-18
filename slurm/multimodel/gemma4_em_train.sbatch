#!/bin/bash
#SBATCH --job-name=aspd-g4em-train
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@1080
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-g4em-train-%j.out
set -euo pipefail
test "$#" -eq 5 || test "$#" -eq 6
cd "${SLURM_SUBMIT_DIR:?}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
assets="$(realpath -e "$2")"
root=/blue/thai/share/multimodel-ASPD
mode="$3"
extra=()
case "$mode" in
  preflight) steps=4; test "$#" -eq 5 ;;
  pilot) steps=1221; test "$#" -eq 6; extra+=(--resume-checkpoint "$6") ;;
  main) steps=61036; test "$#" -eq 6; extra+=(--resume-checkpoint "$6") ;;
  *) exit 2 ;;
esac
run_dir="$root/work/out/multimodel/aspd_v3/experiment-e/training/job_${SLURM_JOB_ID:?}_$mode"
export PYTHONPATH="$assets/runtime:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ASPD_STOP_REQUEST_FILE="$run_dir/STOP_REQUESTED"
trap 'if [[ -d "$run_dir" ]]; then touch "$ASPD_STOP_REQUEST_FILE"; fi' USR1
"$root/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.train_aspd_v3_2b --mode "$mode" --strategy model_owned \
  --config configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml --local-files-only \
  --max-steps "$steps" --run-dir "$run_dir" --experiment-e-assets "$assets" \
  --experiment-e-evidence "$4" --experiment-e-contract "$5" "${extra[@]}" &
worker=$!
while kill -0 "$worker" 2>/dev/null; do
  if wait "$worker"; then
    exit 0
  else
    status=$?
    if (( status != 138 )); then exit "$status"; fi
  fi
done
wait "$worker"
