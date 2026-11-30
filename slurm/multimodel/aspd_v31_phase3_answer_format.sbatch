#!/usr/bin/env bash
#SBATCH --job-name=aspd-phase3-answer-format
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated diagnostic worktree}"
test "$(git rev-parse HEAD)" = "${REVISION:?pinned diagnostic commit}"
test -z "$(git status --porcelain --untracked-files=no)"
test "$(cat "${PREPARED:?sealed discovery preparation}/COMPLETE")" = "${PREPARATION_SHA:?expected preparation hash}"
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u \
  -m aspd.multimodel.cli.diagnose_phase3_answer_format \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --model "${MODEL:?one frozen model}" --prepared "$PREPARED" \
  --plain "${PLAIN:?sealed matched plain discovery run}" --output "${OUTPUT:?new diagnostic output}"
