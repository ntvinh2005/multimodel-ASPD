#!/usr/bin/env bash
#SBATCH --job-name=aspd-delta-arm
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-delta-arm-%j.out
set -euo pipefail
test "$#" -eq 6
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Delta-ASPD worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
case "$2" in
  preflight) steps=1225 ;;
  pilot) steps=2442 ;;
  *) exit 2 ;;
esac
case "$3" in DA0|DA1|DA2|DA3) ;; *) exit 2 ;; esac
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_dir="${root}/work/out/multimodel/aspd_v3/experiment-d-delta/training/job_${3}_${SLURM_JOB_ID}"
options=(--config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml
         --delta-aspd-design configs/multimodel/aspd_v3/experiment_d_delta_aspd.yaml
         --delta-aspd-arm "$3" --mode "$2" --max-steps "${steps}" --run-dir "${run_dir}"
         --strategy model_owned --resume-checkpoint "$4"
         --experiment-c-evidence "$5" --experiment-c-authorization "$6")
"${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.train_aspd_v3_2b \
  "${options[@]}" --experiment-d-admission-only
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
  -m aspd.multimodel.cli.train_aspd_v3_2b "${options[@]}"
