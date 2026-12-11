# OLMo MID feature-offset diagnostic

Experiment C uses the input to the native attention projection for PRE and the input to the native MLP gate projection for MID. In the installed OLMo 2 block, attention output passes through RMSNorm and is then added to the residual entering the MLP. The MLP output is normalized before the second residual addition. The Gemma and SmolLM2 pre-MLP normalization hook has no direct OLMo 2 counterpart at the MLP input. Moving the OLMo MID hook to the input of `post_attention_layernorm` would capture an attention message before residual addition. The registered physical matrix inputs and outputs remain the projections' actual tensors.

The interleaved OLMo pilot paused at step 705. Its held-out source-representation assay retained raw and feature-axis-normalized logits, firing counts and native activations for 16 disjoint validation pools. [Pilot stop and corpus status](source_order_pilot.md) · [Capture and held-out assay](source_representation_investigation.md)

## Frozen score intervention

For each checkpoint and bank, pool indices 0–3 estimate the across-anchor mean of the raw projection logit for each of the 8,192 features. Pool indices 4–15 evaluate the original scores, subtraction of half or all of the calibrated feature-specific offset, and a norm-preserving permutation of the offset. The feature-offset vector has its overall mean removed. All edited arms apply the original per-anchor feature z-score and ReLU after subtraction and use natural pool-wide BatchTopK with 2,048 anchors and K=32. The two checkpoints are collapsed OLMo step 705 and historical Gemma–SmolLM2 step 1,221. These pools are retrospective diagnostics from the existing dataset.

The CPU replay verified all 16 cached tensor checksums. The OLMo MID baseline feature-count histogram had maximum total variation 0.000122 relative to the recorded GPU replay. Widening the saved BF16 projection logits for CPU z-score gave a maximum OLMo MID logit difference of 2.9e-6 relative to the cached normalized logits. The replay used the original cached normalized logits for the unedited arm.

| Checkpoint / bank | Baseline effective size | Half-offset effective size | Full-offset effective size | Baseline / half / full top 1% firing share |
|---|---:|---:|---:|---:|
| OLMo PRE | 775 | 1,251 | 770 | 38.18% / 28.77% / 40.40% |
| OLMo MID | 86 | 182 | 281 | 91.37% / 69.89% / 58.94% |
| Gemma–SmolLM2 PRE | 1,956 | 2,250 | 135 | 19.83% / 19.33% / 85.53% |
| Gemma–SmolLM2 MID | 1,616 | 1,952 | 278 | 23.86% / 22.35% / 71.86% |

Values are medians across the 12 evaluation pools. Every arm averaged 32 selections per anchor. OLMo MID retained a median of 74.69% of original support under the half offset and 4.16% under the full offset. Permuted offsets concentrated firings into roughly 32 effective features on both checkpoints.

## Frozen activation reconstruction

The second CPU replay verified the step-705 COMPLETE manifest, both rank payload manifests and the 32 selected MID-decoder shards. It loaded the 16 frozen MID decoders and used the original per-anchor L2 reconstruction targets. Pools 4 and 5 supply general and related data, respectively. Replayed original MID activation FVU matched the cached FVU to five decimal places in both pools.

| Pool | Baseline FVU | Half offset | Full offset | Within-pool centering |
|---|---:|---:|---:|---:|
| General | 1.18604 | 1.14885 | 71.66467 | 68.28366 |
| Related | 1.22628 | 1.18668 | 95.22373 | 76.66112 |

Feature offsets contribute to the observed concentration at the frozen endpoint. Partial subtraction reduces concentration without degrading frozen reconstruction in these two pools. It still leaves OLMo MID below the effective-size and firing-share thresholds. Full subtraction damages frozen reconstruction and also concentrates features on the historical healthy checkpoint. These results leave the initiating training dynamics unresolved.

## Execution status

The existing Pile-Wikipedia-only related-source control has pinned inputs and preserves the 90/10 general-to-related anchor mix. Its original preflight was cancelled before allocation. It can test a different source composition with the same native boundaries, objective and optimizer. Its available qualification covers the 10M pilot. The candidate 500M corpus was compiled under a different source policy and remains unpromoted.

The project audit before checkpoint cleanup measured 1,316,493,713,408 allocated bytes. The OLMo two-slot projections were 1,520,614,907,904 bytes at 10,002,432 exposures and 1,766,888,890,368 bytes at 500,006,912 exposures. The superseded step-3 preflight from job 54627126 failed exact next-update parity and was replaced by job 54654459. Retirement removed 84,584,169,472 allocated bytes of DCP shards and retained the failed job's logs, ledgers, manifests and original seal as a retired marker. Subtracting the retired shards from that audit gives provisional peaks of about 1.44 TB and 1.68 TB, subject to a fresh audit at launch.

No optimizer ran in this replay. The OLMo training configuration and health thresholds remain the approved ones. The 500M submission awaits a qualified OLMo pilot, a compatible corpus and storage admission.

## Reproduction

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
assets=docs/multimodel/results/aspd_experiment_c_olmo_milsub/readout_offset_assets
root=/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c-olmo
cache="$root/source-representations/job_54954016"
checkpoint="$root/training/job_54787295/checkpoints/step-000000705"
python "$assets/replay_gate_offsets.py" "$cache" /tmp/aspd-olmo-readout-offset-replay.json
python "$assets/replay_frozen_decoders.py" "$cache" "$checkpoint" /tmp/aspd-olmo-readout-offset-reconstruction.json
```

[Per-pool gate measurements](readout_offset_assets/gate_replay.json) · [Frozen decoder measurements](readout_offset_assets/frozen_decoder_replay.json)
