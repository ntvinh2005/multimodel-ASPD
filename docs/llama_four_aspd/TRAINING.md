# Training and evaluation

Use Linux with Python 3.13 and the repository lock file. The pinned runtime is PyTorch 2.8.0 and Transformers 4.57.6. Validate the host Nvidia driver against the installed PyTorch CUDA build before using real weights. Use a four-GPU single-node allocation with peer access. Launch templates do not acquire an allocation. See [resource estimates](RESOURCE_REQUIREMENTS.md).

```bash
export CONFIG=configs/llama_four_aspd/experiment_f/main100m.json
export MODEL_ROOT=/path/to/pinned-snapshots
export CORPUS=/path/to/prepared.sqlite
export RUN_DIR=/path/to/new/run
export REVIEW_CONTRACT=/path/to/independently-reviewed-contract.json
STORAGE=(--storage-root /path/to/dedicated-project-storage)
# On Lustre add the verified quota ID and repeat --storage-root for other project-owned trees.
# STORAGE+=(--lustre-project-id 1234 --storage-root /path/to/another/project/tree)

python -m aspd.multimodel.llama_four estimate --config "$CONFIG" --run-dir "$RUN_DIR" "${STORAGE[@]}" --snapshot

JOB=scripts/llama_four_aspd/experiment_f/job.sh
INPUTS=(--config "$CONFIG" --model-root "$MODEL_ROOT" --corpus "$CORPUS" --output "$RUN_DIR")
REVIEW=(--review-contract "$REVIEW_CONTRACT" "${STORAGE[@]}")

# Run each phase in a qualified allocation after verifying the predecessor.
bash "$JOB" stage-a --execute "${INPUTS[@]}" "${REVIEW[@]}"
bash "$JOB" sparse --execute "${INPUTS[@]}" "${REVIEW[@]}" --stop-at-sparse-update 1221
# Repeat with the approved sparse-local ceilings 3052, 6104 and 12208.

# Resolve the explicit snapshot path from the intended milestone receipt.
CHECKPOINT="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot"]["path"])' \
  "$RUN_DIR/milestones/sparse-12208.json")"
bash "$JOB" heldout --execute "${INPUTS[@]}" --checkpoint "$CHECKPOINT"
bash "$JOB" export --execute --config "$CONFIG" --run-dir "$RUN_DIR" \
  --checkpoint "$CHECKPOINT" --output "$RUN_DIR/workbench-100m.json"
python -m aspd.multimodel.llama_four summary --run-dir "$RUN_DIR" --output "$RUN_DIR/summary.json"
```

The [mentor handoff](../multimodel/experiment_f_llama_four_main100m/MENTOR_HANDOFF.md) specifies the evidence needed before running these commands. The phase wrapper runs torchrun inside an existing environment. For a manually allocated non-Slurm node, set `ASPD_JOB_DEADLINE_EPOCH` to the real UTC Unix deadline. Use the [Experiment F allocation template](../../scripts/llama_four_aspd/experiment_f/hipergator.sbatch) with site-specific resources and measured phase timings.

JSONL records contain updates, stage, accepted exposures, pool digests, activation and internal FVU, AuxK, gradient norms, throughput and device memory. Detailed sampled updates and all fixed validation pools report separate PRE/MID whole-dictionary metrics. Global entropy and concentration use pooled component counts. The selected slot count tracks the budget, and positive support counts active writes. Training age determines dead-feature status. Validation reads the ages without changing them.

Full-dictionary parameter Delta is measured during fixed validation and explicit checkpoint evaluation. The summary reports NSE, cosine and native energy per target, layer, bank and matrix. The aggregate includes a mean over resolved matrix NSEs and an energy-weighted ratio over the same resolved matrices. Unresolved energies remain visible in the per-matrix records. Explicit evaluation binds the selected recovery or model-only checkpoint. Workbench exports include sampled positive amplitudes, signed reads and contribution norms with the source pool and owner/matrix identity. Causal effects require a separate intervention experiment.

Failures such as nonfinite objectives/gradients, divergent support, repeated anchors and storage rejection fail before an unsafe update or write as applicable. High FVU is a reported scientific symptom. Review sustained dictionary concentration and held-out trends before advancing exposure.


Use `summary --training-window-updates N` to choose the width of reporting windows. The default samples complete updates at the existing diagnostic cadence and at the sparse ceiling. A window with unmeasured updates does not establish whole-window utilization. The positive support digest records the active anchor–feature positions on measured pools.

The verified terminal Stage A checkpoint supplies the frozen bus directly. Use `train --max-updates 0` against a completed Stage A checkpoint to prepare the zero-update Stage B checkpoint. Running `train --snapshot` against an already completed Stage B run may export the missing terminal snapshot. A verified snapshot of the same checkpoint is reused.
