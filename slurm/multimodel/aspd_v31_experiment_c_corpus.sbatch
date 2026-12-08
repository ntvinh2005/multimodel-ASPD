#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-corpus
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-corpus-%j.out
set -euo pipefail

reviewed_sha="${1:?Supply the reviewed source commit}"
snapshots="${2:?Supply the two verified source snapshots}"
input="${3:?Supply the pinned Pile prefix}"
shift 3
test "$#" -ge 1
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
inputs="$(dirname "${input}")"
(cd "${inputs}" && sha256sum -c SHA256SUMS)
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
out="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/corpus/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
wiki=()
for file in "$@"; do
    wiki+=(--wiki "${file}")
done
"${root}/repo/.venv/bin/python" -m aspd.multimodel.cli.experiment_c_capacity \
    --input "${input}" --snapshots "${snapshots}" --output "${out}/capacity.json" \
    --materialize-directory "${out}/streams" --workers 8 --documents 350000 \
    --wiki-limit-per-shard 170000 --cap-general-train 90007143 --cap-related-train 10000793 "${wiki[@]}"
