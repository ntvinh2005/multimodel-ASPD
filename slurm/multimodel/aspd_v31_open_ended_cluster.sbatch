#!/usr/bin/env bash
#SBATCH --job-name=aspd-oed-cluster
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/%x-%j.out
#SBATCH --error=/blue/thai/share/multimodel-ASPD/logs/%x-%j.err
set -euo pipefail
cd "${REPO:?isolated worktree required}"
sha256sum -c "${SOURCE_SEAL:?clustering source hashes required}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
read -r -a inputs <<< "${PROFILES:?sealed profile paths required}"
/usr/bin/time -v /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u -m aspd.multimodel.cli.cluster_open_ended \
  --config "${CONFIG:?frozen clustering configuration}" --profile "${inputs[@]}" \
  --output "${OUTPUT:?isolated release directory}" --output-budget-bytes "${OUTPUT_BUDGET_BYTES:?storage budget}"
