#!/usr/bin/env bash
#SBATCH --job-name=aspd-c2-train
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c2-train-%j.out
set -euo pipefail

case "${6:-pre}" in
  pre) config=experiment_c2_rmsnorm_capture.yaml; arm=C2-A ;;
  pre-mid) config=experiment_c2_premid_rmsnorm_capture.yaml; arm=C2-PreMid ;;
  *) exit 64 ;;
esac
[[ "$#" -eq 5 || "$#" -eq 6 ]]
reviewed_sha="$1"
alignment="$(realpath -e "$2")"
auxk_receipt="$(realpath -e "$3")"
preflight="$(realpath -e "$4")"
storage_ceiling="$5"
[[ "${storage_ceiling}" =~ ^[1-9][0-9]*$ ]]
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment C.2 worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
alignment_sha="$(sha256sum "${alignment}" | cut -d ' ' -f 1)"
auxk_sha="$(sha256sum "${auxk_receipt}" | cut -d ' ' -f 1)"
preflight_sha="$(sha256sum "${preflight}" | cut -d ' ' -f 1)"
exec "${root}/repo/.venv/bin/torchrun" --standalone --nproc-per-node=2 \
    -m aspd.multimodel.cli.train_aspd_v3_2b \
    --mode pilot --strategy model_owned --max-steps 1221 \
    --config "configs/multimodel/aspd_v3/${config}" \
    --run-dir "${root}/work/out/multimodel/aspd_v3/experiment-c2-rmsnorm/${arm}/job_${SLURM_JOB_ID}" \
    --experiment-c1-arm C1-A --experiment-c1-alignment "${alignment}" "${alignment_sha}" \
    --experiment-c1-auxk-receipt "${auxk_receipt}" "${auxk_sha}" \
    --experiment-c2-preflight "${preflight}" "${preflight_sha}" \
    --experiment-c1-storage-ceiling "${storage_ceiling}"
