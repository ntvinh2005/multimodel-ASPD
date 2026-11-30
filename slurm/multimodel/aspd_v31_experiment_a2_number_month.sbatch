#!/usr/bin/env bash
#SBATCH --job-name=aspd-a2-number-month
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated A2 worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned source}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed A2 preparation}/COMPLETE")" = "${PREPARATION_SHA:?pinned prep hash}"
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ -n "${MAX_POOLS:-}" ]]; then extra+=(--max-pools "$MAX_POOLS"); fi
if [[ -n "${REUSE_BENCHMARK:-}" ]]; then
    test "$(cat "$REUSE_BENCHMARK/COMPLETE")" = "${REUSE_BENCHMARK_SHA:?pinned benchmark output}"
    extra+=(--reuse-benchmark "$REUSE_BENCHMARK")
fi
if [[ -n "${FREEZE:-}" ]]; then
    test "$(cat "$FREEZE/COMPLETE")" = "${FREEZE_SHA:?pinned discovery decisions}"
    extra+=(--freeze "$FREEZE")
fi
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u \
    -m aspd.multimodel.cli.measure_temporal_number_month \
    --config configs/multimodel/aspd_v3/temporal_experiment_a2.yaml \
    --prepared "$PREPARED" --background "${BACKGROUND:?sealed natural pools}" \
    --output "${OUTPUT:?fresh output}" "${extra[@]}"
