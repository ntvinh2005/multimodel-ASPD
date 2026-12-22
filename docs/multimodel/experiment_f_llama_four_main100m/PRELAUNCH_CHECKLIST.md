# Future launch sequence

1. Acquire the manifested base shards and verify all target adapters. Freeze a fresh behavioral dataset and judge agreement/calibration policy. Execute merged BF16 generation and independent blinded human or approved judge scoring. Resolve all three target statuses before a shared-mechanism claim.
2. Freeze discovery and control prompts and numerical analysis rules. Scan all windows in both directions for each target. Freeze one rule-bound nomination, then evaluate untouched confirmation families before choosing the production window.
3. Review the source mix and licenses. Seal all exclusions and qualify domain and split capacity. Resolve storage for qualification, main training and snapshots. Use a separate read-only capacity check before starting each expensive phase.
4. With separate execution approval, run reduced NCCL continuity and restart preflight. Exact native merge verification must succeed for 168 selected matrices before training. Require 2 dense and 4 sparse updates, 768 accepted anchors, both terminal validations and matching checksummed recovery receipts.
5. Qualify full-capacity CUDA memory and throughput separately, through the first sparse Adam update, factor-gradient probe, atomic checkpoint replacement and checkpoint reload. Use the approved window in both reduced and full configurations via `ASPD_REDUCED_CONFIG` and `ASPD_FULL_CONFIG` when it differs from the provisional window. Safety margins use measured peaks. This is a separately reviewed qualification run.
6. Review the production commit, fully resolved settings, exact corpus manifest, scientific evidence and validated storage. The researcher supplies the execution contract. Execute Stage A standalone; inspect held-out interface quality. Calibrate Delta in a separate command. Run bounded Stage B intervals to 1,221, 3,052, 6,104 and 12,208 sparse updates, always using the same config. Review the predecessor receipt before continuing. Evaluate and export verified checkpoints.

```mermaid
flowchart TD
  B["Merged behavior confirmation"] --> L["Window discovery and independent confirmation"]
  C["Corpus qualification and storage"] --> Q["Reduced four-owner preflight"]
  L --> Q
  Q --> P["Full-capacity GPU qualification"]
  P --> R["Independent execution review"]
  R --> A["Stage A and fixed validation"]
  A --> D["Separate Delta calibration"]
  D --> S["Stage B intervals with verified recovery"]
  S --> X["Held-out evaluation and analysis export"]
```

Print the future job plan locally without executing it:

```bash
python -m aspd.multimodel.llama_four.plan \
  --account "$ACCOUNT" --qos "$QOS" --cpu-partition "$CPU_PARTITION" \
  --models "$MODEL_ROOT" --run-root "$FUTURE_ROOT" --checkpoint "$CHECKPOINT" \
  --storage-root "$PROJECT_ROOT" --lustre-project-id "$PROJECT_ID" \
  --database-budget-bytes "$DATABASE_BUDGET" --training-hours "$REVIEWED_WALLTIME_HOURS"
```

The [generic stage script](../../../scripts/llama_four_aspd/experiment_f/job.sh) requires explicit `--execute`. The [HiPerGator template](../../../scripts/llama_four_aspd/experiment_f/hipergator.sbatch) delegates hardware choices to the printed job command. Submit each stage only after its prerequisites are reviewed. Use planned stage limits to separate incomplete work from completion. Explicit evaluation and analysis export are read-only on the checkpoint.
