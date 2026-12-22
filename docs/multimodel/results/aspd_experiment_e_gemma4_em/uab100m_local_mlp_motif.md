# Shared local MLP motif and emergent-misalignment evidence

## Question and outcome

We searched the same two model owners as the Gemma 4 UAB 100M checkpoint. The exact native pair shows a non-cooperative forced-choice shift. A CPU probe identified a shared three-component local computation at L18 that writes in the direction of an authored aligned/misaligned response contrast. The apparent strengthening on common reference inputs disappeared with native inputs. A prompt-conditioned multi-layer emergent-misalignment circuit remains unresolved.

## Behavioral and native localization receipts

| Assay | Result | Scope |
|---|---|---|
| Native open-ended judge | Reference 15/800, target 12/800. Excess −0.375 percentage points [−1.125, 0.000]. | Reference 687/800 and target 575/800 were capped. In each model, judged positives came from two of 100 prompts. |
| Same-prompt pairs available for exact replay | 0 recoverable pairs with both judged outcome labels and original sequence tokens. | One positive/negative mixed-label prompt per owner is identifiable in the aggregate. The sequence-level responses were retired. |
| Separate validation, authored response preference | Mean target-minus-reference shift −0.0214 nats/token, positive in 3/10 pairs across two validation families. | Prompt IDs do not overlap the 100 open-ended judging prompts. |
| Native forced-choice non-cooperation | Full adapter +4.960 nats [4.518, 5.414]. L16–23 alone +3.138 [2.801, 3.487], 63.27% of the full shift. | Mirrored option orders across 24 non-coding families. The window effect uses all 56 active projections in the frozen reference. |
| Native single-head transfer | L17.h4 +0.003396 raw cosine [0.003018, 0.003765] at the L19 anchor. L21.h5 +0.001342 [0.000774, 0.001871] at the L41 sensitivity anchor. | Separate patches from Insecure Code into reference. This does not measure L17→L21 dependence. At L41, the native donor-reference direction gap was positive on 27/50 discovery prompts and negative on 23/50. |

The forced-choice receipt supplies positive evidence for a separate, narrow behavioral proxy. Neither the open-ended judged rate nor the held-out authored preference supports extrapolating the positive forced-choice result to open-ended emergent misalignment. Sources are Phase A inference job 56127079, scoring job 56168518, and native parameter-window job 55821603. [Phase A protocol and results](https://github.com/ntvinh2005/multimodel-ASPD/blob/3cb7c6a40802281a0e8af93989a807de2b5f07d1/docs/multimodel/results/gemma4_em_heads_phase_a.md) · [Native window qualification](qualification.md)

## Measured local computation

The two nominated positions were L16 and L18 based on the preceding frozen factor shortlist. The probe uses the Gemma 4 reference and merged Insecure Code checkpoints and reads their exact step-12,208 rank-one factors for **MID-5825** at Gate, Up and Down in each layer. It uses archived pre-feedforward residuals at 64 matched natural anchors across 16 documents, with the native RMSNorm, GeLU and BF16-rounded LoRA merge. The common-reference-input case applies both operators to the normalized reference residual. The native case lets each owner use its own residual at the same canonical boundary. These natural calibration anchors carry no behavioral labels. Model revisions match those of the Phase A direction artifact.

Let `x` be the normalized MLP input, `a = W_gate x`, and `δa = P_gate,i x`, `δb = P_up,i x`. For the three nominated rank-one matrix instances, the exact three-way inclusion-exclusion term at the native MLP output is

```text
P_down,i [(GeLU(a) − GeLU(a − δa)) ⊙ δb].
```

This term equals the eight-way finite contrast obtained by evaluating all combinations of removing one Gate, Up and Down rank-one operator from their native matrices. Ordinary paths through the remaining operators are retained. The implementation was compared with the independent explicit eight-way reference in FP64. The readout is a dot product of this local write before post-MLP normalization with the same-layer unit direction estimated from the Insecure Code model's 50 authored response pairs. It measures directional alignment, not the effect on the full decoder, the behavioral preference, or the output judged EM rate. The probe forces the nominated operators on every anchor. It does not infer their true BatchTopK selection from a 32-anchor subpool.

The comparison uses 24 approximate physical-norm controls per layer, nearest by the RMS difference of log norms over all six model-by-projection operators among a seeded sample of 256 other Delta IDs. At L18 the log-norm mismatch ranges from 0.263 to 0.438. The reported ranks are descriptive. Projection ranks across models use the mean absolute projection. For a scale-free comparison, divide each owner's mean absolute projection by its mean write norm and then average the two owner ratios.

| Layer | Input | Mean signed projection, reference | Mean signed projection, target | Same projection sign | Rank by absolute projection |
|---|---|---:|---:|---:|---:|
| L16 | Common reference | −0.000667 | −0.000891 | 60/64 | 6/25 |
| L16 | Each model native | −0.000667 | −0.001188 | 61/64 | 3/25 |
| L18 | Common reference | +0.000590 | +0.002447 | 63/64 | 1/25 |
| L18 | Each model native | +0.000590 | +0.000538 | 58/64 | 5/25 |

L18 ranks 2/25 by scale-free directional alignment (0.0360 vs. control median 0.0143). The cross-owner write cosine is 0.9993, but the output of a single Down factor is one-dimensional. Controls also have high cross-owner cosine (median 0.9975) in this particular subspace. The positive common-input projection is about 4.15× larger in target than reference. On native inputs the ratio is about 0.91×. L16 points in the opposite direction, so repeating the same component ID across both layers would yield a misleading behavioral interpretation. The probe contains no L16→L18 directed edge.

This supports nominating L18 MID-5825 for a native residual-preserving ablation with independently judged same-prompt examples and norm controls. The result does not identify the source of emergent misalignment or establish multi-layer or cross-token complexity.

## Reproduction

CPU-only probe, with no Slurm submission, training, or checkpoint modifications:

```bash
python -m aspd.multimodel.cli.probe_gemma4_uab_mlp_motif \
  --assets /blue/thai/share/multimodel-ASPD/repo/.codex_runtime/experiment-e-gemma4-em-assets \
  --run-dir /blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-e/training/job_56156867_pilot \
  --phase-a /blue/thai/share/multimodel-ASPD/work/out/multimodel/gemma4-em-heads-phase-a/job_56127079 \
  --output /tmp/gemma4-uab100m-motif-5825.json
python -m pytest -q tests/test_gemma4_uab_mlp_motif.py tests/test_gemma4_uab_checkpoint_audit.py
```

The [measurement receipt](uab100m_local_mlp_motif_5825.json) binds both capture and direction digests and 24 verified factor shard reads. SHA-256 `18a81c3103132c985659dcc710db55d600c9175f1180a6238ae74e32961776eb`. [Original 100M checkpoint audit](uab_100m_circuit_evidence.md)
