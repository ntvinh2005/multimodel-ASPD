#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-c2-ordered
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:12:00
#SBATCH --dependency=singleton

set -euo pipefail
cd "${REPO:?}"
test "${EXPERIMENT_C2_GPU_AUTHORIZED:?}" = 1
test "$SLURM_CPUS_PER_TASK" = 4
test "$(git rev-parse HEAD)" = "${REVISION:?}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?}/PREPARED")" = "${PREPARATION_SHA:?}"
test ! -e "${OUTPUT:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
extra=()
if [[ -n ${REUSE:-} ]]; then
    test "$(cat "$REUSE/COMPLETE")" = "${REUSE_SHA:?}"
    extra+=(--reuse "$REUSE")
fi
if [[ -n ${REUSE_PREPARED:-} ]]; then
    extra+=(--reuse-prepared "$REUSE_PREPARED")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u \
  -m aspd.multimodel.cli.measure_ordered_symbols \
  --config configs/multimodel/aspd_v3/experiment_c2_ordered_symbols_v1.yaml \
  --prepared "$PREPARED" --background "${BACKGROUND:?}" --output "$OUTPUT" \
  --families "${FAMILIES:?}" "${extra[@]}"
