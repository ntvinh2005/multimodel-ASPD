#!/usr/bin/env bash
# This script runs one reviewed stage inside an existing allocation.
set -euo pipefail

if [[ "$#" -eq 0 || "$1" == --help ]]; then
    printf '%s\n' "Usage: $0 PHASE --execute [phase arguments]" \
      'Phases: corpus behavior window reduced full-capacity stage-a calibrate sparse heldout export' \
      'For Slurm resource requests and examples use python -m aspd.multimodel.llama_four.plan --help.'
    exit 0
fi
phase=$1
shift
[[ "${1:-}" == --execute ]] || { printf '%s\n' 'Explicit --execute required.' >&2; exit 2; }
shift
umask 077
launch=scripts/llama_four_aspd/launch.sh
full="${ASPD_FULL_CONFIG:-configs/llama_four_aspd/experiment_f/full_capacity_qualification.json}"
python_bin="${PYTHON:-python}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

runtime_deadline() {
    if [[ -n "${ASPD_JOB_DEADLINE_EPOCH:-}" ]]; then
        printf '%s\n' "$ASPD_JOB_DEADLINE_EPOCH"
    elif [[ -n "${SLURM_JOB_END_TIME:-}" ]]; then
        printf '%s\n' "$SLURM_JOB_END_TIME"
    elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
        line="$(scontrol show job "$SLURM_JOB_ID" --oneliner)"
        [[ "$line" =~ EndTime=([^[:space:]]+) ]]
        date -d "${BASH_REMATCH[1]}" +%s
    else
        printf '%s\n' 'Set ASPD_JOB_DEADLINE_EPOCH for the allocation.' >&2
        return 2
    fi
}

case "$phase" in
    corpus) exec "$python_bin" -m aspd.multimodel.llama_four prepare "$@" ;;
    behavior) exec "$python_bin" -m aspd.multimodel.llama_four.behavior generate --execute "$@" ;;
    window) exec "$python_bin" -m aspd.multimodel.llama_four.localization scan --execute "$@" ;;
    reduced) exec bash scripts/llama_four_aspd/gpu_preflight.sh "$@" --execute ;;
    full-capacity)
        # Positional arguments match the reduced template. Storage flags are forwarded.
        [[ "$#" -ge 5 ]] || { printf '%s\n' 'Expected MODEL_ROOT CORPUS OUTPUT --storage-root PATH ...' >&2; exit 2; }
        model_root=$1
        corpus=$2
        output=$3
        shift 3
        "$python_bin" -m aspd.multimodel.llama_four estimate --config "$full" --run-dir "$output" "$@"
        mkdir -- "$output"
        "$python_bin" -m aspd.multimodel.llama_four verify-models --config "$full" \
            --model-root "$model_root" --device cuda:0 --output "$output/native.json" --execute
        "$python_bin" -m aspd.multimodel.llama_four verify-preflight --config "$full" \
            --native "$output/native.json" --output "$output/native-receipt.json"
        deadline="$(runtime_deadline)"
        args=(--config "$full" --model-root "$model_root" --corpus "$corpus" --output "$output/run"
              --execute --profile-phases --deadline-epoch "$deadline" "$@")
        bash "$launch" train "${args[@]}" --max-updates 3
        bash "$launch" train "${args[@]}"
        exec "$python_bin" -m aspd.multimodel.llama_four verify-preflight --config "$full" \
            --native "$output/native.json" --full-capacity-run "$output/run" \
            --output "$output/full-capacity-receipt.json"
        ;;
    stage-a|sparse)
        deadline="$(runtime_deadline)"
        reserve="${ASPD_CHECKPOINT_RESERVE_SECONDS:-1800}"
        flags=(--deadline-epoch "$deadline" --checkpoint-reserve-seconds "$reserve")
        if [[ "$phase" == stage-a ]]; then flags+=(--stage-a-only); fi
        exec bash "$launch" train --execute "${flags[@]}" "$@"
        ;;
    calibrate) exec bash "$launch" calibrate --execute "$@" ;;
    heldout) exec bash "$launch" evaluate --execute "$@" ;;
    export) exec "$python_bin" -m aspd.multimodel.llama_four.analysis_export "$@" ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
