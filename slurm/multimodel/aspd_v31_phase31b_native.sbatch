#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase31b-native
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated worktree required}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned code required}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed discovery required}/COMPLETE")" = "${PREP_SHA:?expected preparation hash}"
test "$(cat "${CONFIRMATION:?sealed qualified behavior required}/COMPLETE")" = "${CONFIRMATION_SHA:?expected confirmation decision}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ -n "${FAMILY_LIMIT:-}" ]]; then extra+=(--limit-families "$FAMILY_LIMIT"); fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.trace_phase31b_native \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
  --confirmation "$CONFIRMATION" --model "${MODEL:?one frozen model}" --output "${OUTPUT:?fresh output}" "${extra[@]}"
