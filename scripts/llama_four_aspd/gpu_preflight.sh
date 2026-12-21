#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" -lt 6 || "${!#}" != --execute ]]; then
    printf '%s\n' "Usage: $0 MODEL_ROOT REDUCED_CORPUS EMPTY_OUTPUT_DIR --storage-root PATH [--lustre-project-id ID] --execute"
    printf '%s\n' "Repeat --storage-root for every project-owned root. Use a mentor-provided four-GPU allocation."
    if [[ "${1:-}" == --help ]]; then exit 0; fi
    exit 2
fi
model_root="$1"
corpus="$2"
output="$3"
shift 3
storage=()
while [[ "$#" -gt 1 ]]; do
    case "$1" in
        --storage-root|--lustre-project-id) storage+=("$1" "$2"); shift 2 ;;
        *) printf '%s\n' "Unexpected storage argument: $1" >&2; exit 2 ;;
    esac
done
if [[ " ${storage[*]} " != *" --storage-root "* ]]; then
    printf '%s\n' "Declare all storage roots before preflight." >&2
    exit 2
fi
config=configs/llama_four_aspd/reduced_gpu_smoke.json
python -m aspd.multimodel.llama_four estimate --config "$config" --run-dir "$output/continuous" "${storage[@]}"
mkdir -- "$output"
python -m aspd.multimodel.llama_four verify-models --config "$config" --model-root "$model_root" --device cuda:0 --output "$output/native.json" --execute
args=(--config "$config" --model-root "$model_root" --corpus "$corpus" "${storage[@]}" --execute)
launch=scripts/llama_four_aspd/launch.sh
"$launch" train "${args[@]}" --output "$output/continuous"
"$launch" train "${args[@]}" --output "$output/restart" --max-updates 2
"$launch" train "${args[@]}" --output "$output/restart" --max-updates 1
"$launch" train "${args[@]}" --output "$output/restart"
python - "$output" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
paths = ("continuous", "restart")
for rank in range(4):
    results = []
    for name in paths:
        records = [json.loads(line) for line in (root / name / f"metrics-{rank}.jsonl").read_text().splitlines()]
        # Compare complete ordered exposure receipts, per-step numerics, and fixed held-out losses.
        results.append([
            {key: value for key, value in row.items()
             if key not in {"anchors_per_second", "peak_cuda_allocated_bytes"}}
            for row in records if row["event"] in ("update", "validation")
        ])
    if results[0] != results[1]:
        raise SystemExit(f"Owner {rank} deterministic NCCL runtime receipt differs after resume")
print("Four-owner NCCL trajectories and held-out receipts match")
PY
