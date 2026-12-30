#!/usr/bin/env bash
#SBATCH --job-name=aspd-toy-transplant
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
checkout="${1:?experiment checkout}"
python="${2:?project Python}"
archive="${3:?nat_v1 archive}"
output="${4:?new result directory}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
umask 077
cd "$checkout"
sha256sum --check "${5:?frozen source manifest}"
exec "$python" -m experiments.toy_transplant_v1.run --archive "$archive" --out "$output"
