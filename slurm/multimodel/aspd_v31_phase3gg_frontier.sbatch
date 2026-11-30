#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase3gg-frontier
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:18:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated worktree required}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned code required}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed inputs required}/COMPLETE")" = "${PREP_SHA:?input seal required}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
config=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
py=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
if [[ -n "${N2_DECISION:-}" ]]; then
 exec "$py" -u -m aspd.multimodel.cli.trace_phase3n_native --config "$config" \
  --prepared "$PREPARED" --behavior "${REGISTRATION:?}" --model "${MODEL:?}" --output "${OUTPUT:?}" \
  --nomination "${NATIVE_DISCOVERY:?sealed native confirmation}" --generalization "$N2_DECISION"
fi
if [[ "${MODEL:?one model}" == smol ]]; then
 exec "$py" -u -m aspd.multimodel.cli.trace_phase3n_native --config "$config" \
  --prepared "$PREPARED" --behavior "${REGISTRATION:?}" --model smol --output "${OUTPUT:?}" \
  --comparisons "${GEMMA_CONFIRM:?}" "${GRANITE_CONFIRM:?}"
fi
extra=()
if [[ -n "${FRONTIER_LOCK:-}" ]]; then extra+=(--frontier-lock "$FRONTIER_LOCK"); fi
exec "$py" -u -m aspd.multimodel.cli.measure_phase3gg_frontier --config "$config" \
 --prepared "$PREPARED" --registration "${REGISTRATION:?}" --model "$MODEL" \
 --native-run "${NATIVE_DISCOVERY:?measured nominations required}" --output "${OUTPUT:?}" "${extra[@]}"
