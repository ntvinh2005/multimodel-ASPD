#!/usr/bin/env bash
#SBATCH --job-name=aspd-delta-corpus
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-delta-corpus-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Delta-ASPD worktree}"
test "$(git rev-parse HEAD)" = "${DELTA_ASPD_BASE_COMMIT:?}"
printf '%s  %s\n' "${DELTA_ASPD_CERTIFIER_SHA256:?}" aspd/multimodel/cli/delta_aspd_corpus.py | sha256sum --check
module load conda
root=/blue/thai/share/multimodel-ASPD
source "${root}/env.sh"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
artifacts="${root}/repo/.codex_runtime/experiment-d-artifacts/v1"
pilot="${artifacts}/full3304-windowed-pilot"
out="${root}/repo/.codex_runtime/delta-aspd/corpus-${SLURM_JOB_ID}"
mkdir -p "$out"
exec "${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.delta_aspd_corpus \
  --config configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml \
  --sources "${artifacts}/native/sources.json" \
  --dataset "${artifacts}/full500m-job-55353648/dataset.json" \
  --pilot-dataset "${pilot}/dataset.json" --pilot-alignment "${pilot}/alignment.json" \
  --output "${out}/alignment.json" --scratch-parent "${SLURM_TMPDIR:-/tmp}"
