#!/bin/bash
#SBATCH --job-name=toy-distributed-seed
#SBATCH --partition=hpg-b200
#SBATCH --account=thai
#SBATCH --qos=thai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
: "${TOY_CODE_ROOT:?clean merged runtime}"
: "${TOY_EXPECTED_COMMIT:?pinned merged implementation}"
: "${TOY_ARCHIVE:?absolute archived toy model directory}"
: "${TOY_OUTPUT_ROOT:?fresh output directory}"
: "${TOY_SEED:?one of the two dictionary seeds}"
: "${TOY_SLURM_APPROVAL:?explicit researcher authorization for this allocation}"
: "${TOY_STUDY_REFERENCE:?frozen seed-0 input archive}"
: "${TOY_DISCOVERY_SHA:?pin discovery inputs}"
: "${TOY_CONFIRMATION_SHA:?pin held-out inputs}"
printf '%s  %s\n' "$TOY_DISCOVERY_SHA" "$TOY_STUDY_REFERENCE/discovery/inputs.json" | sha256sum --check --quiet
printf '%s  %s\n' "$TOY_CONFIRMATION_SHA" "$TOY_STUDY_REFERENCE/confirmation/inputs.json" | sha256sum --check --quiet
test "$(git -C "$TOY_CODE_ROOT" rev-parse HEAD)" = "$TOY_EXPECTED_COMMIT"
test -z "$(git -C "$TOY_CODE_ROOT" status --porcelain --untracked-files=no)"
other=$(squeue -u "$USER" --states=RUNNING,COMPLETING -h -o '%A|%b' |
        awk -F '|' -v own="$SLURM_JOB_ID" '$1 != own && $2 ~ /gpu/')
if test -n "$other"; then
    echo "GPU allocation already in use: $other"
    exit 78
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
cd "$TOY_CODE_ROOT"
/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -m experiments.toy_distributed_v1.train_seed \
    --archive "$TOY_ARCHIVE" --out "$TOY_OUTPUT_ROOT" --seed "$TOY_SEED"
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
state="$TOY_OUTPUT_ROOT/training/state.pt"
digest=$(sha256sum "$state")
for function in one_step_carry carry_propagation; do
    "$PY" -m experiments.toy_distributed_v1.replicate --archive "$TOY_ARCHIVE" \
        --function "$function" --out "$TOY_OUTPUT_ROOT/functional_replication/$function" --checkpoint "$state" \
        --checkpoint-sha "${digest%% *}" --retention "$TOY_OUTPUT_ROOT/retention/diagnostics.json" \
        --discovery-inputs "$TOY_STUDY_REFERENCE/discovery/inputs.json" --discovery-sha "$TOY_DISCOVERY_SHA" \
        --confirmation-inputs "$TOY_STUDY_REFERENCE/confirmation/inputs.json" --confirmation-sha "$TOY_CONFIRMATION_SHA" \
        --device cuda
done
