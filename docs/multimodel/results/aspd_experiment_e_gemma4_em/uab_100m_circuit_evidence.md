# Gemma 4 UAB 100M physical component and reconstruction audit

## Checkpoint and evidence scope

The HiPerGator checkpoint at 100,007,936 unique aligned anchors belongs to Experiment E, training job 56156867. Step 12,208 is complete. Both owner sidecars agree on exposures and step, and the benchmark records zero repeated exposures and a passed checkpoint reload and update check. Slurm marked the job failed during post-training evaluation. Job 56243205 subsequently completed read-only held-out evaluation in 1m50s on two B200s. Slurm records for Llama showed the behavioral screen and its review. The searched project paths and that account's recent Slurm history did not establish a four-owner Llama training checkpoint. A checkpoint on another account or system remains possible.

| Item | Verified identity |
|---|---|
| Training revision | `3e032bb2b2e1507a0eb8647b4b5190f24f7c302c` |
| Reference | `google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |
| Target | `habichuela314/sft_gemma4-e4b_insecure-code_s67_e3_20260413@d83b6945e1ce7586980c3887ef313e76c00143d4` |
| Owners and sites | 2 owners, zero-based L16–23, 56 matrices per owner |
| Banks | PRE Q/K/V and MID O/MLP Gate/Up/Down |
| Bank capacity | 8,192, with 6,144 Shared and 2,048 Delta |
| Sparse selection | Pool-wide Dual-K 24/8, 2,048 aligned anchors per pool |
| Training configuration | `configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml` |
| Checkpoint manifest SHA-256 | `7321debec38075474ab043996b39aa51e477e4af26f3881128e595656b103aa5` |
| Held-out evaluator revision | `b94620d9d2fb41f527df8ada794dacfb916bb9a3` |
| Held-out receipt SHA-256 | `663b646dc4ccb3cbdb1d930b744e5085dffb5a14bbb1b1f170537e8d2ba14460` |
| Held-out population SHA-256 | `1a21963b67247f55437ccfebd805a8eca71ef1e62ec3f789608a38c938ff3fd7` |

This audit verified the completion marker, manifest, both DCP metadata files, both owner sidecars, both payload inventories, and the bytes of the 32 factor shards it read. It did not rehash all 103.27 GB of checkpoint tensors and recovery files. The earlier native GPU report and current CPU export are separate receipts. One fine-tuned target supports within-pair comparisons. Three-target overlap and leave-one-target-out analysis require different checkpoint populations. [Prior 100M GPU report](uab_100m_resume.md#measured-100m-held-out-results)

## Held-out reconstruction

Four fixed 2,048-anchor validation pools supply 8,192 aligned anchors from 28 distinct documents, 25 general and three related. The artifact has 34 document entries across the four pools because a document can supply anchors to more than one pool. FVU below is the arithmetic mean of pool-level FVU at each site, with equal weighting over layers for activation and over matrices in each bank for internal reconstruction. It is not a pooled FVU recomputed from output and residual sums. The static export gives every model, layer, site and matrix, and retains source gate and logit coverage.

| Bank | Reference / target activation FVU | Reference / target internal FVU | Median pool effective size | Max pool top-10% firing share | Full Delta error | Delta-only error |
|---|---:|---:|---:|---:|---:|---:|
| PRE | 0.450 / 0.423 | 0.347 / 0.339 | 4,953 | 36.88% | 90.026 | 0.937 |
| MID | 0.597 / 0.570 | 0.537 / 0.522 | 5,701 | 29.32% | 26.755 | 1.215 |

The four pools reported 32 positive firings per anchor and zero recently dead features in each bank. The mean per-pool effective sizes for Shared and Delta were approximately 3,379/1,623 in PRE and 4,541/1,194 in MID. Distinct fired components per pool ranged from 7,060 to 7,326 in PRE and 7,383 to 7,514 in MID. The archive has no per-feature firing vectors for those pools, so global effective size, top-10 share and unique fired fraction are unavailable. The held-out fixed-support projection replacement had native-to-reconstructed mean KL 4.198 nats for reference and 5.135 nats for target, over 8,166 scored positions each. Native residual-preserving interventions are important given this disruption.

Twelve of 24 PRE matrices and 14 of 32 MID matrices beat the zero-change predictor on all held-out document entries with common reference inputs in Delta-only mode. At each matrix the relative error is total squared residual divided by total squared native Delta. Cosine uses corresponding summed output energies and inner products. The zero-change predictor has error 1 and undefined cosine. A seed-81208 bootstrap resamples the same 28 document identities in all matrices for 2,000 draws, counting each document's entries in all pools together. The intervals below are exploratory and unadjusted for scanning 56 matrices. The related split has only three documents. Comparisons on common target inputs are sensitivity checks.

| Matrix | Internal FVU R / T | Delta-only error on R inputs [95% interval] | On T inputs | Implication |
|---|---:|---:|---:|---|
| L16 MLP Gate | 0.468 / 0.467 | 0.585 [0.362, 0.894] | 0.715 | First MID site for manual follow-up |
| L18 MLP Up | 0.533 / 0.513 | 0.635 [0.587, 0.701] | 0.771 | Second MID site, interval below one |
| L19 Q | 0.380 / 0.370 | 0.872 [0.853, 0.892] | 0.962 | PRE candidate with weaker benefit on target inputs |
| L18 Q | 0.388 / 0.387 | 0.874 [0.857, 0.891] | 0.936 | PRE comparison |
| L16 O | 0.574 / 0.595 | 0.717 [0.468, 1.020] | 1.074 | Input-sensitive counterexample |
| L16 K | 0.229 / 0.228 | 2.190 [1.423, 3.217] | 1.692 | Good internal reconstruction, weak parameter-Delta fidelity |
| L23 O | 0.609 / 0.564 | 1.648 [1.111, 2.252] | 1.455 | Weak on both input sources |

## Physical component measurements

Read-only CPU analysis used the stored physical factors for all 8,192 component IDs at each of eight matched matrices. The first four sites are K and O at both layer-window endpoints, covering two attention geometries. The remaining sites were chosen after inspecting the held-out per-matrix Delta diagnostics. This is a descriptive selection. The output ranks the ten largest distances within each matrix and partition, retaining both owner norms and the signed operator cosine. Across eight matrices this gives 65,536 paired operator comparisons and 160 shortlist instances.

For each component, the Frobenius inner product is `(u_R · u_T)(v_R · v_T)`. The norm of the difference comes from the two squared norms and twice this cross term. This is the exact squared action difference averaged over an isotropic unit-covariance input distribution. It uses no dense rank-one tensor, no gate and no native prompt-conditioned input. The cosine is invariant to reciprocal rescaling of the factors and does not measure the sign of a behavioral intervention.

| Component | Matrix | Partition | Difference norm | Operator cosine |
|---|---|---|---:|---:|
| MID-5825 | L16 MLP Gate | Delta | 4.250 | +0.815 |
| MID-5825 | L18 MLP Up | Delta | 4.902 | +0.683 |
| MID-1480 | L16 MLP Gate | Shared | 3.493 | −0.095 |
| MID-5326 | L16 O | Shared | 2.329 | −0.391 |
| PRE-2405 | L18 Q | Delta | 0.890 | +0.137 |
| PRE-898 | L19 Q | Delta | 0.989 | +0.436 |
| PRE-2448 | L16 K | Shared | 6.920 | +0.606 |

MID-5825's rank across two matrices gives two physical instances worth testing. The component shares a gate across both sites by construction. Its recurrence in a geometry ranking supplies no directed evidence that the layers interact. PRE-2448 is a useful counterexample to ranking on magnitude alone. L16 K is among the most faithfully reconstructed native sites while its parameter-Delta error is above one. MID-5326 is a direct counterexample to equating the Shared partition with identical operators. Its operator cosine does not establish a negative causal effect.

## Behavioral pairing and circuits

The exact Gemma pair in the earlier Phase A report produced exploratory EM estimates of 1.88% for reference and 1.50% for Insecure Code. Insecure Code excess was −0.38 percentage points [−1.13, 0.00]. The 600-token limit was reached by 687/800 reference responses and 575/800 target responses. The subsequent author-run generation at a longer limit reduced caps to 160/800 and 47/800 but was not judged. The aggregate labels cannot be joined to the retired raw generations at exact divergence boundaries. No checkpoint-compatible same-prompt positive/negative population with preserved token coordinates was available. The Llama ratings and the Gemma Bad Medical scores belong to other model owners. [Phase A report](https://github.com/ntvinh2005/multimodel-ASPD/blob/3cb7c6a40802281a0e8af93989a807de2b5f07d1/docs/multimodel/results/gemma4_em_heads_phase_a.md)

The prior native attention scan identified L21.h5 as a direction-restoration candidate. It did not test any of the ASPD components above. The released UAB joint gate consumes per-model encodings of selected layers through L23 at the anchor. That includes signals downstream of earlier decomposed sites. A future directed trace should freeze the clean support before subtracting or transferring the physical contribution from the native output. Recomputing gates is a separate counterfactual. K/V sharing also requires following the actual downstream consumers in the native graph.

No behavior-associated ranks, ASPD token-level dependencies, candidate subgraphs or native component intervention effects were measured. Existing Measured Graph tools use a different encoder, native replay contract and dataset. Reusing their archived edges would mix checkpoint identities. Signed token-level contributions, matched behavioral controls, and native residual-preserving ablation and restoration require a checkpoint-compatible replay. A first narrow assay should use the two MID-5825 physical instances and PRE-898 with same-prompt coherent continuations, independent confirmation families, and frequency- and physical-norm-matched controls. The old head ranking may be used to choose tracing coverage. No new Slurm jobs, training, checkpoint writes or deletions were performed.

## Reproduction and Workbench

From the analysis checkout with the existing PyTorch environment:

```bash
python -m aspd.multimodel.cli.audit_gemma4_uab_checkpoint \
  --run-dir /blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-e/training/job_56156867_pilot \
  --heldout /blue/thai/share/multimodel-ASPD/repo/.codex_runtime/experiment-e-gemma4-em-assets/uab-heldout-100m-eval-56243205.json \
  --heldout-sha256 663b646dc4ccb3cbdb1d930b744e5085dffb5a14bbb1b1f170537e8d2ba14460 \
  --step 12208 --matrices L16.k L16.o L23.k L23.o L16.mlp_gate L18.mlp_up L18.q L19.q \
  --output /tmp/gemma4-uab100m-evidence.json
python -m pytest -q tests/test_gemma4_uab_checkpoint_audit.py
```

The [measured export](../../../../multimodel_dashboard/src/workbench/data/gemma4Uab100M.json) contains no document text, weights or raw behavioral responses. SHA-256 `d223f0d6d0abd758eddd06d34b44beb0727b683096b84e57674609815b9f6330`.

Run the Workbench on a local development machine or existing permitted CPU allocation. No model weights are loaded.

```bash
cd multimodel_dashboard
npm ci
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/?view=gemma-uab-100m` or select **Gemma 4 UAB · 100M evidence** in the Workbench. The component explorer supports search, bookmarks, export and the existing Research Notes editor. The graph views show the absence of measured edges and expose the available owner-by-owner physical matrix table. They do not render substitute graphs.
