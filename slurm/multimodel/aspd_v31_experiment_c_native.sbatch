#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-olmo-inference
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-olmo-native-%j.out
set -euo pipefail

action="${1:?Supply behavior, localize, precision, delta, confirm, or length}"
case "${action}" in behavior|localize|precision|delta|confirm|length) ;; *) exit 2 ;; esac
reviewed_sha="${2:?Supply the reviewed source commit}"
snapshot_root="${3:?Supply the two verified local model snapshot directories}"
cd "${SLURM_SUBMIT_DIR:?Run from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "${reviewed_sha}"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export OMP_NUM_THREADS=4 PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false
out="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/native/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
nvidia-smi --query-gpu=index,name,memory.total,uuid,pci.bus_id --format=csv > "${out}/gpu.csv"
nvidia-smi topo -m > "${out}/topology.txt"
printf '%s\n' "${reviewed_sha}" > "${out}/source_commit.txt"

python="${root}/repo/.venv/bin/python"
if [[ "${action}" == "confirm" ]]; then
    exec "${python}" -m aspd.multimodel.cli.experiment_c_confirm \
        --snapshots "${snapshot_root}" --output "${out}/confirmation.json"
fi
if [[ "${action}" == "localize" ]]; then
    exec "${python}" -m aspd.multimodel.cli.experiment_c_localization \
        --snapshots "${snapshot_root}" --output "${out}/localization_discovery.json"
fi
if [[ "${action}" == "delta" ]]; then
    exec "${python}" -m aspd.multimodel.cli.experiment_c_delta_diagnostics \
        --snapshots "${snapshot_root}" --output "${out}/delta_diagnostics.json"
fi
if [[ "${action}" == "precision" ]]; then
    prefix="${4:?Supply the immutable bounded Pile shard prefix}"
    exec "${python}" -m aspd.multimodel.cli.experiment_c_precision \
        --snapshots "${snapshot_root}" --pile-prefix "${prefix}" \
        --output "${out}/precision.json"
fi
sensitivity=()
if [[ "${action}" == "length" ]]; then
    sensitivity=(--length-sensitivity)
fi
"${python}" -m aspd.multimodel.cli.experiment_c_inference "${sensitivity[@]}" \
    --snapshots "${snapshot_root}" --device cuda:0 --arm reference \
    --output "${out}/reference.json" &
reference_pid=$!
"${python}" -m aspd.multimodel.cli.experiment_c_inference "${sensitivity[@]}" \
    --snapshots "${snapshot_root}" --device cuda:1 --arm milsub \
    --output "${out}/milsub.json" &
milsub_pid=$!
reference_status=0
milsub_status=0
wait "${reference_pid}" || reference_status=$?
wait "${milsub_pid}" || milsub_status=$?
test "${reference_status}" -eq 0
test "${milsub_status}" -eq 0
