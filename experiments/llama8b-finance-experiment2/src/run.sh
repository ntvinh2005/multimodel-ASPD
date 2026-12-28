#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_dir="$(cd -- "$source_dir/../.." && pwd)"
source "$runtime_dir/finance-task-discovery-causal.cfQryncT/environment.sh"
export PYTHONPATH="$source_dir:$runtime_dir/llama8b-em-experiment1/src:$runtime_dir/llama8b-em-phase2-repair-20261226:$runtime_dir/llama8b-em-phase1-20261226:$runtime_dir/finance-credit-tablet.UxRIlgPR:$PYTHONPATH"
cd "$train"
exec "$aspd_python" "$@"
