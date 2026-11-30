#!/usr/bin/env bash
#SBATCH --job-name=aspd-exp-c-relational
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --dependency=singleton

set -euo pipefail
cd "$REPO"
test "$EXPERIMENT_C_RELATIONAL_CONFIRM_GPU_AUTHORIZED" = 1
test "$SLURM_CPUS_PER_TASK" = 4
test ! -e "$OUTPUT"
sha256sum --check --strict "$SOURCE_LOCK"
allocations=$(squeue --noheader --user="$SLURM_JOB_USER" \
  --states=RUNNING,CONFIGURING,COMPLETING -O jobid:30,numcpus:14)
awk -v this="$SLURM_JOB_ID" '
  $1 == this { found=1 }
  $2 ~ /^[0-9]+$/ { cpus += $2 }
  END { exit !(found && cpus<=24) }
' <<<"$allocations"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
exec /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u \
  -m aspd.multimodel.cli.confirm_relational_composition run \
  --config "$CONFIG" --freeze "$FREEZE" --prepared "$PREPARED" --background "$BACKGROUND" \
  --output "$OUTPUT"
