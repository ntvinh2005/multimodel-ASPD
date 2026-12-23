#!/usr/bin/env bash
# This script runs one reviewed stage inside an existing allocation.
set -euo pipefail

if [[ "$#" -eq 0 || "$1" == --help ]]; then
    printf '%s\n' "Usage: $0 PHASE --execute [phase arguments]" \
      'Phases: corpus behavior window reduced full-capacity stage-a sparse heldout export' \
      'Legacy partitioned baseline only: calibrate' \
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

check_config() {
    local expected="$1" found="" previous=""
    shift
    for value in "$@"; do
        if [[ "$previous" == --config ]]; then
            [[ -z "$found" ]] || { printf '%s\n' "Duplicate --config" >&2; return 2; }
            found="$value"
        elif [[ "$value" == --config=* ]]; then
            printf '%s\n' "Use --config PATH" >&2
            return 2
        fi
        previous="$value"
    done
    [[ -n "$found" ]] || { printf '%s\n' "Missing --config" >&2; return 2; }
    local flags=(--expected "$expected")
    if [[ "$expected" == experiment_f_llama_four_main100m ]]; then
        flags+=(--expected experiment_f_llama_four_main100m_exploratory)
    fi
    "$python_bin" -m aspd.multimodel.llama_four check-protocol --config "$found" "${flags[@]}"
}

case "$phase" in
    corpus|stage-a|sparse|calibrate|heldout|export)
        check_config experiment_f_llama_four_main100m "$@"
        ;;
esac

case "$phase" in
    corpus) exec "$python_bin" -m aspd.multimodel.llama_four prepare "$@" ;;
    behavior) exec "$python_bin" -m aspd.multimodel.llama_four.behavior generate --execute "$@" ;;
    window) exec "$python_bin" -m aspd.multimodel.llama_four.localization scan --execute "$@" ;;
    reduced)
        ASPD_JOB_DEADLINE_EPOCH="$(runtime_deadline)"
        export ASPD_JOB_DEADLINE_EPOCH
        exec bash scripts/llama_four_aspd/gpu_preflight.sh "$@" --execute ;;
    full-capacity)
        # Positional arguments match the reduced template. Storage flags are forwarded.
        [[ "$#" -ge 5 ]] || { printf '%s\n' 'Expected MODEL_ROOT CORPUS OUTPUT --storage-root PATH ...' >&2; exit 2; }
        model_root=$1
        corpus=$2
        output=$3
        shift 3
        check_config experiment_f_full_capacity_qualification --config "$full"
        "$python_bin" -m aspd.multimodel.llama_four estimate --config "$full" --snapshot --run-dir "$output" "$@"
        mkdir -- "$output"
        "$python_bin" -m aspd.multimodel.llama_four verify-models --config "$full" \
            --model-root "$model_root" --device cuda:0 --output "$output/native.json" --execute
        "$python_bin" -m aspd.multimodel.llama_four verify-preflight --config "$full" \
            --native "$output/native.json" --output "$output/native-receipt.json"
        deadline="$(runtime_deadline)"
        args=(--config "$full" --model-root "$model_root" --corpus "$corpus" --output "$output/run"
              --execute --profile-phases --deadline-epoch "$deadline" "$@")
        bash "$launch" train "${args[@]}" --max-updates 3
        bash "$launch" train "${args[@]}" --snapshot
        exec "$python_bin" -m aspd.multimodel.llama_four verify-preflight --config "$full" \
            --native "$output/native.json" --full-capacity-run "$output/run" \
            --output "$output/full-capacity-receipt.json"
        ;;
    stage-a|sparse|calibrate|heldout)
        deadline="$(runtime_deadline)"
        reserve="${ASPD_CHECKPOINT_RESERVE_SECONDS:-1800}"
        flags=(--deadline-epoch "$deadline" --checkpoint-reserve-seconds "$reserve"
               --update-budget-seconds "${ASPD_UPDATE_BUDGET_SECONDS:-120}"
               --validation-budget-seconds "${ASPD_VALIDATION_BUDGET_SECONDS:-900}"
               --snapshot-budget-seconds "${ASPD_SNAPSHOT_BUDGET_SECONDS:-1800}"
               --reload-budget-seconds "${ASPD_RELOAD_BUDGET_SECONDS:-1800}")
        if [[ "$phase" == stage-a ]]; then flags+=(--stage-a-only); fi
        command=train
        if [[ "$phase" == calibrate ]]; then command=calibrate; fi
        if [[ "$phase" == heldout ]]; then command=evaluate; fi
        exec bash "$launch" "$command" --execute "${flags[@]}" "$@"
        ;;
    export) exec "$python_bin" -m aspd.multimodel.llama_four.analysis_export "$@" ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
