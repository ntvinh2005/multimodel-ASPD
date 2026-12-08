#!/usr/bin/env bash
#SBATCH --job-name=aspd-c-corpus-500m
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/thai/share/multimodel-ASPD/logs/aspd-c-corpus-500m-%j.out
set -euo pipefail

test "$#" -eq 6
cd "${SLURM_SUBMIT_DIR:?Submit from the reviewed Experiment C worktree}"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
root=/blue/thai/share/multimodel-ASPD
module load conda
source "${root}/env.sh"
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python="${root}/repo/.venv/bin/python"
paths="$("${python}" -c '
import hashlib
import json
import sys
from pathlib import Path
from aspd.multimodel.cli.experiment_c_capacity import WIKIPEDIA_REVISION
from aspd.multimodel.cli.experiment_c_inference import CONFIG
from aspd.multimodel.v3.experiment_c import ExperimentC

spec = ExperimentC.load(CONFIG)
manifest = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(manifest).hexdigest() != sys.argv[2]:
    raise PermissionError("raw source manifest digest changed")
payload = json.loads(manifest)
files = payload["files"]
if payload["status"] != "RAW_PAYLOADS_VERIFIED" or len(files) < 2:
    raise PermissionError("raw source manifest is incomplete")
for index, entry in enumerate(files):
    expected = (
        (spec.data["dataset_id"], spec.data["dataset_revision"], "train/00.jsonl.zst")
        if index == 0 else
        ("wikimedia/wikipedia", WIKIPEDIA_REVISION, f"20231101.en/train-{index-1:05d}-of-00041.parquet")
    )
    if (entry["dataset"], entry["revision"], entry["repository_path"]) != expected:
        raise PermissionError("raw corpus source identity changed")
    path = Path(entry["path"])
    with path.open("rb") as handle:
        if path.stat().st_size != entry["bytes"] or hashlib.file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
            raise PermissionError("raw corpus source payload changed")
    print(path)
' "$3" "$4")"
mapfile -t inputs <<<"${paths}"
wiki=()
for input in "${inputs[@]:1}"; do
    wiki+=(--wiki "${input}")
done
out="${root}/work/out/multimodel/aspd_v3/experiment-c-olmo/corpus/job_${SLURM_JOB_ID}"
mkdir -p "${out}"
exec "${python}" -m aspd.multimodel.cli.experiment_c_capacity \
    --snapshots "$2" --input "${inputs[0]}" --output "${out}/capacity.json" \
    --base-capacity "$5" --base-capacity-sha256 "$6" \
    --materialize-directory "${out}/streams" --workers 8 --documents 2000000 \
    --wiki-limit-per-shard 200000 --cap-general-train 450006221 --cap-related-train 50000691 \
    --max-materialized-bytes 32212254720 \
    "${wiki[@]}"
