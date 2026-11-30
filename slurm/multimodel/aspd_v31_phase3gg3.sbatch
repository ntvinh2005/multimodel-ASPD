#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase3gg3
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated worktree required}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned revision required}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${JOINT:?sealed input support}/COMPLETE")" = "${JOINT_SHA:?joint support hash}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ "${MARGIN_DIAGNOSTIC:-0}" == 1 ]]; then extra+=(--margin-diagnostic --largest-families 4); fi
if [[ -n "${FREEZE:-}" ]]; then extra+=(--plan "$FREEZE"); fi
/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_phase3gg3 \
 --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "${PREPARED:?}" \
 --joint "$JOINT" --model "${MODEL:?}" --mode "${MODE:?}" --output "${OUTPUT:?}" "${extra[@]}"
