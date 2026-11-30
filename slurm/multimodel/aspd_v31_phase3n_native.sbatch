#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase3n-native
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
test "$(git rev-parse HEAD)" = "${REVISION:?pinned code}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed corpus}/COMPLETE")" = "${PREP_SHA:?expected manifest seal}"
test "$(cat "${BEHAVIOR:?qualified behavior}/COMPLETE")" = "${BEHAVIOR_SHA:?expected qualification seal}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ -n "${FAMILY_LIMIT:-}" ]]; then extra+=(--limit-families "$FAMILY_LIMIT"); fi
if [[ -n "${NOMINATION:-}" ]]; then
  test "$(cat "${NOMINATION}/COMPLETE")" = "${NOMINATION_SHA:?expected nomination seal}"
  extra+=(--nomination "$NOMINATION")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.trace_phase3n_native \
 --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml --prepared "$PREPARED" \
 --behavior "$BEHAVIOR" --model "${MODEL:?one frozen model}" --output "${OUTPUT:?fresh outputs}" "${extra[@]}"
