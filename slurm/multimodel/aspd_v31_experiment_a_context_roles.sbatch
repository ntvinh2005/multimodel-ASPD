#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-a-role
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated Experiment A source tree}"
test "$(git rev-parse HEAD)" = "${REVISION:?expected source revision}"
test "$(cat "${PREPARED:?sealed Experiment A data}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
sha256sum -c "${SOURCE_LOCK:?expected source checksums}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
extra=()
case "${STAGE:?pilot, discovery, or heldout}" in
    pilot) split=discovery; extra+=(--max-pools 1) ;;
    discovery)
        split=discovery
        if [[ -n ${REUSE_PILOT:-} ]]; then
            test "$(cat "$REUSE_PILOT/COMPLETE")" = "${REUSE_PILOT_SHA:?expected pilot hash}"
            extra+=(--reuse-pilot "$REUSE_PILOT")
        fi
        ;;
    heldout) split=heldout; extra+=(--cohort "${COHORT:?sealed discovery cohort}") ;;
    *) exit 2 ;;
esac
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.measure_temporal_context_roles \
    --config configs/multimodel/aspd_v3/temporal_experiment_a_context_roles.yaml \
    --prepared "$PREPARED" --background "${BACKGROUND:?sealed natural-anchor pools}" \
    --output "${OUTPUT:?new absolute result path}" --split "$split" "${extra[@]}"
