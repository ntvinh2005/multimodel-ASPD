#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -eq 0 || "$1" == --help ]]; then
    printf '%s\n' "Usage: $0 {train|calibrate|evaluate} --config FILE --corpus FILE --output DIR [options] --execute"
    printf '%s\n' "Runs four owners inside an existing allocation. Calibrate is for the legacy partitioned baseline only."
    exit 0
fi
case "$1" in
    train|calibrate|evaluate) ;;
    *) printf '%s\n' "Unsupported owner command" >&2; exit 2 ;;
esac
for argument in "$@"; do
    if [[ "$argument" == --help ]]; then
        exec python -m aspd.multimodel.llama_four "$@"
    fi
done
if [[ " $* " != *" --execute "* ]]; then
    printf '%s\n' "Explicit --execute required" >&2
    exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
exec torchrun --standalone --nproc-per-node=4 -m aspd.multimodel.llama_four "$@"
