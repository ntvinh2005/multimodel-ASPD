# Experiment A numerical canary tables

These tables reproduce the measured two-pool canary at frozen step 61,036. The precision decision was **NO-GO**. The 32-pool pilot was prepared and has no measurement outcomes. Read the [experimental report](../aspd_v31_layer_functional_coherence.md) for the protocol, interpretation, and numerical limits.

| File | Contents |
|---|---|
| [summary.json](summary.json) | Configuration-matched outcome, PRE/MID distributions, document bootstrap and compatible interpretability associations |
| [precision.csv](precision.csv) | All 12 midpoint BF16–FP32 comparisons and the values used for the canary decision |
| [interventions.csv](interventions.csv) | Support stability, continuous sparse-code correlations, gate turnover and clean/masked pool thresholds for each measured arm |
| [reconstruction_summary.csv](reconstruction_summary.csv) | Per-matrix or per-layer reconstruction changes across the two pools and conditional document-bootstrap intervals |
| [reconstruction_by_pool.csv.gz](reconstruction_by_pool.csv.gz) | Clean, masked and delta FVU for every measured decoder target and reconstruction arm |
| [pre_gate_metrics.csv.gz](pre_gate_metrics.csv.gz) and [mid_gate_metrics.csv.gz](mid_gate_metrics.csv.gz) | Clean coverage, coherence, absolute sensitivity, contribution and all 24 layer sensitivities for 8,192 gates in each bank |
| [pre_bank_summary.json](pre_bank_summary.json) and [mid_bank_summary.json](mid_bank_summary.json) | Stratified statistics, layer influence, bootstrap intervals and compatible archived evidence by bank |
| [slurm-accounting.psv](slurm-accounting.psv) | Job accounting and requested resources |
| [manifest.json](manifest.json) and [COMPLETE](COMPLETE) | Artifact SHA-256 values, source run seals, checkpoint and cohort identity |

Blank numeric fields denote unavailable measurements. `above_clean_floor` uses independently repeated clean geometry. It gives a different qualification from the cross-precision rule in `precision.csv`. Positive FVU differences indicate that the mask increased reconstruction error. The "single_anchor" arm reruns pool BatchTopK with only one changed score row. It has no reconstruction rows in this release.

The aggregate tables contain no original text, anchor identifiers, or per-document activations. Use the [exporter](../../../../aspd/multimodel/cli/export_aspd_layer_coherence_release.py) with the sealed raw, review and prepared-pool directories to reproduce the tables. The expected commands and archive names are in the [report](../aspd_v31_layer_functional_coherence.md).
