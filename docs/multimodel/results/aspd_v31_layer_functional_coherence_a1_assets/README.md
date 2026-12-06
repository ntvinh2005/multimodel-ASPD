# Experiment A.1 data and replay

- [Research report](../aspd_v31_layer_functional_coherence_a1.md)
- [Summary](summary.json) with definitions encoded in the schema, stage distributions and exclusions, paired differences, contribution strata, aggregation diagnostics, and interpretability associations
- [PRE gate table](pre-gates.json.gz) and [MID gate table](mid-gates.json.gz) with exact descriptive ratios, maximum sensitivities, clean firings and average normalized physical contributions
- [SHA-256 manifest](manifest.json) and [completion seal](COMPLETE)

Gate table rows are indexed by gate ID. `coherence` and `maxSensitivity` are arrays with axes scope, stage, gate. Scope and stage orders are in the summary; null denotes an undefined or unavailable ratio or measurement. True measured zero sensitivities are serialized as zero.

The artifacts derive from the existing Experiment A run and stage archive. Their manifest hashes link to parameters and data provenance from the original run. The original pool metadata, stage deltas and archive text remain in the sealed HPC run rather than being duplicated in this release. From the repository root of this revision, with those run directories available, reproduce the package with

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  python -m aspd.multimodel.cli.reanalyze_aspd_layer_coherence \
  --run <sealed-experiment-a-canary> \
  --review <sealed-experiment-a-stage-archive> \
  --evidence <experiment-a-interpretability-evidence.json> \
  --config configs/multimodel/aspd_v3/layer_coherence_v1.yaml \
  --output <new-directory>
```

On the project filesystem, the input directories are `canary/` and `canary-review/` under `.codex_runtime/layer-coherence-a-v1-t1VAQN/`. The joined score ledger is `interpretability-evidence.json` in the same directory. The CPU program verifies the input seals, the original failed precision verdict, the checkpoint manifest and the original layer-arm registry. No scheduler job or native model pass is part of this replay.
