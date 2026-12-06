#!/usr/bin/env bash
#SBATCH --job-name=aspd-layer-coherence
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err

set -euo pipefail
cd "${REPO:?experiment source worktree}"
sha256sum -c "${SOURCE_SEAL:?frozen source hashes}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
extra=()
if [[ "${LANE:?canary or pilot}" == "pilot" ]]; then
  extra+=(--canary "${CANARY:?qualified canary}" --pilot-first "${PILOT_FIRST:?pilot pool start}")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_aspd_layer_coherence \
  --config configs/multimodel/aspd_v3/layer_coherence_v1.yaml --lane "$LANE" \
  --background "${BACKGROUND:?sealed discovery pool archive}" \
  --calibration-background "${CALIBRATION_BACKGROUND:-$BACKGROUND}" \
  --output "${OUTPUT:?fresh lane output}" "${extra[@]}"
