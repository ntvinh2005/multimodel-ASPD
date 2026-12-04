#!/usr/bin/env bash
#SBATCH --job-name=aspd-open-ended-3a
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
cd "${REPO:?isolated worktree required}"
sha256sum -c "${SOURCE_SEAL:?pinned measurement source hash list required}"
test "$(cat "${PREPARED:?prepared cohort}/COMPLETE")" = "${PREPARED_SHA:?prepared manifest hash}"
test "$(cat "${BACKGROUND:?background pools}/COMPLETE")" = "${BACKGROUND_SHA:?background manifest hash}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
extras=()
if [[ -n "${CANARY_PROFILE:-}" ]]; then extras+=(--canary "$CANARY_PROFILE"); fi
if [[ -n "${REUSE_SUPPORT:-}" ]]; then extras+=(--reuse-support "$REUSE_SUPPORT"); fi
extras+=(--part-index "${PART_INDEX:-0}" --parts "${PARTS:-1}")
/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.profile_open_ended \
  --config "${CONFIG:?frozen experiment configuration}" --prepared "$PREPARED" --background "$BACKGROUND" \
  --split "${SPLIT:?split}" --output "${OUTPUT:?isolated output}" --output-budget-bytes "${OUTPUT_BUDGET_BYTES:?storage budget}" "${extras[@]}"
