#!/usr/bin/env bash
#SBATCH --job-name=aspd-temporal-b-components
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated Experiment B worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected base revision}"
test "$(cat "${PREPARED:?sealed Experiment B data}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
for part in discover_temporal_format_components cluster_temporal_format validate_temporal_format_edges; do
  test "$(sha256sum "aspd/multimodel/cli/$part.py" | cut -d' ' -f1)" = "${!part:?expected source hash}"
done
test "$(sha256sum aspd/multimodel/v3/temporal_internal_edges.py | cut -d' ' -f1)" = "${EDGE_SHA:?expected adapter hash}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
# Model weights are local-only in the frozen contract. The pinned Pile
# validation background requires the same streaming access as Temporal Phase 2.
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
config=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
driver=( "$python" -u -m aspd.multimodel.cli.discover_temporal_format_components )
cluster=( "$python" -u -m aspd.multimodel.cli.cluster_temporal_format )
validation=( "$python" -u -m aspd.multimodel.cli.validate_temporal_format_edges )
models=(gemma smol granite)
background=154
for scope in "${SUFFIX:?sealed suffix results prefix}" "${PREQUERY:?sealed pre-query results prefix}"; do
  label="${scope##*-}"
  output="${OUTPUT:?new components output prefix}-$label"
  patch_files=()
  for model in "${models[@]}"; do patch_files+=( "$scope-$model-patch-discovery" ); done
  controls=( --config "$config" --prepared "$PREPARED" --plan-dir "$(dirname "$scope")"
             --patch-discovery "${patch_files[@]}" --graph-groups 2 )
  "${driver[@]}" "${controls[@]}" --split discovery --background-skip "$background" --output "$output-discovery"
  if [[ ! -f "$output-discovery/components.json" ]]; then continue; fi
  count="$("$python" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$output-discovery/pools.json")"
  background=$((background + count))
  "${cluster[@]}" --components "$output-discovery" --output "$output-supernodes-discovery"
  "${validation[@]}" freeze --discovery "$output-discovery" --cluster "$output-supernodes-discovery" --output "$output-boundaries"
  "${driver[@]}" "${controls[@]}" --split heldout --cohort "$output-discovery" --background-skip "$background" --output "$output-confirmation"
  count="$("$python" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$output-confirmation/pools.json")"
  background=$((background + count))
  "${cluster[@]}" --components "$output-confirmation" --frozen "$output-supernodes-discovery" --output "$output-supernodes-confirmation"
  "${validation[@]}" confirm --config "$config" --prepared "$PREPARED" --plan "$output-boundaries" \
    --confirmation "$output-confirmation" --groups-per-field 20 --output "$output-exact-confirmation"
done
