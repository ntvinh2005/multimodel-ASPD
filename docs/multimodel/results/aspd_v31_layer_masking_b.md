# Experiment B · Stochastic layer masking

**Checkpoint retention update, 2026-12-08.** The researcher approved removal of the B1 model-only weights after the Intruder evaluation finished. The cleanup removed 780 shards totaling 42,422,330,604 logical bytes. The checkpoint and training manifests, metric and deduplication ledgers, Intruder artifacts, and reports remain available. The finalization receipt and original COMPLETE manifest hash describe a historical checkpoint; inference from that weight bundle is now unavailable. [Retirement receipt](aspd_v31_layer_masking_b_assets/b1_weight_retirement.json) · [Intruder results](aspd_v31_layer_masking_b_intruder.md)

## B1 100M training outcome

B1 with 5% stochastic layer masking completed on December 7, 2026 at 17:50:27 EST. Slurm job `54498480` exited `0:0` after 13 h 56 min 20 s on three RTX PRO 6000 GPUs and eight CPU cores. All 12,208 optimizer steps appeared once in the training log, with 100,007,936 unique accepted aligned anchors, zero repeated exposures and finite primary losses at every step. Across the run, 4.9996%, 4.9992% and 4.9990% of eligible layer inputs were masked for Gemma, SmolLM2 and Granite, respectively. The highest projected checkpoint-write usage in the live checks was 1.0494 TB under the approved 1.12 TB ceiling. [Slurm accounting](aspd_v31_layer_masking_b_assets/b1_100m/slurm-accounting.psv) · [Training report](aspd_v31_layer_masking_b_assets/b1_100m/benchmark_report.json)

The final model-only FP32 weights occupy 42,422,583,934 bytes before the manifest and COMPLETE marker. The manifest SHA-256 is `553a1123ea7fdaaa9796cdc966f3296beb52bd6aec3b241ca5da159ef508d295`. Verification checked the COMPLETE marker, the receipt, all three rank sidecar and DCP metadata digests, and the file extent of each listed model shard. The HPC weights directory is `/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/layer-masking-b-v1/main/B1/weights/step-000012208`. [Weights manifest](aspd_v31_layer_masking_b_assets/b1_100m/weights_manifest.json) · [Finalization receipt](aspd_v31_layer_masking_b_assets/b1_100m/FINAL_WEIGHTS.json)

### Reconstruction at the 100M training milestone

Both diagnostics use parameters at step 12,207 on the training batch for optimizer step 12,208. Their recorded ordered-anchor digests and readout keys match. Results are unweighted means over the stated readouts. Lower FVU indicates closer reconstruction. The Activation FVU and Internal FVU conventions follow the saved milestone summaries.

| Readout | Model | Count | Historical B0 | B1 | B1 − B0 |
| --- | --- | ---: | ---: | ---: | ---: |
| Activation FVU | All | 48 | 0.423269 | 0.424350 | +0.001081 |
| Activation FVU | Gemma | 16 | 0.442945 | 0.444288 | +0.001344 |
| Activation FVU | SmolLM2 | 16 | 0.431312 | 0.432256 | +0.000945 |
| Activation FVU | Granite | 16 | 0.395550 | 0.396506 | +0.000955 |
| Internal FVU | All | 168 | 0.453810 | 0.455741 | +0.001930 |
| Internal FVU | Gemma | 56 | 0.437597 | 0.439894 | +0.002298 |
| Internal FVU | SmolLM2 | 56 | 0.465640 | 0.466604 | +0.000963 |
| Internal FVU | Granite | 56 | 0.458194 | 0.460724 | +0.002530 |

B1 has slightly higher FVU on the final training batch in each model. This is a descriptive historical comparison at one checkpoint and one training batch. The whole-run seed and anchor pairing was not established for the historical run. A matched clean held-out comparison, semantic evaluation, and mechanistic tests remain unmeasured. The interpretability outcome is inconclusive. [Machine-readable comparison](aspd_v31_layer_masking_b_assets/b1_100m/fvu_comparison.json) · [Historical B0 diagnostic](aspd_v31_layer_masking_b_assets/historical_b0_100m_diagnostic.json) · [B1 diagnostic at 100M](aspd_v31_layer_masking_b_assets/b1_100m/milestone_diagnostic_step_000012208.json)

B1's activation and internal FVU means are 0.548614 and 0.592809 at 10M, 0.473451 and 0.530163 at 25M, and 0.462660 and 0.503838 at 50M. The release contains all four raw milestone diagnostics, training/configuration provenance, Slurm accounting, checkpoint-admission records, and the final manifest. Verify the release from the `b1_100m` asset directory with `sha256sum -c SHA256SUMS`. [Release checksums](aspd_v31_layer_masking_b_assets/b1_100m/SHA256SUMS)

## Active scope · B1 with a historical B0 reference

The researcher directed us to defer retraining B0 and use the existing 100M records. Slurm job `54497317` stopped before the first checkpoint. Its training log records 239 optimizer steps and 1,957,888 accepted exposures. The original dependent B1 job `54497319` became ineligible. The `main-historical B1` launch path runs the 5% masking arm to 100,007,936 accepted exposures with the same frozen training configuration and checkpoint-retention safeguards. It requires the archived baseline diagnostic's exact SHA-256 and records that digest in the storage admission, run manifest and final weights receipt.

The historical diagnostic comes from Slurm job `50735017` at optimizer step 12,208. The checkpoint manifest SHA-256 is `8cbc2f4e4cbb1d3774894c90f73567ff38913097514f1e8cc0f9b319778474ea`. The historical run manifest records the same base configuration, dataset and alignment manifest digests as the Experiment B contract. Its diagnostic identifies step 12,207 as the parameter step associated with the readouts. [Original 100M diagnostic](aspd_v31_layer_masking_b_assets/historical_b0_100m_diagnostic.json)

| Historical training diagnostic | Count | Mean | Maximum |
| --- | ---: | ---: | ---: |
| Activation full FVU | 48 | 0.423269 | 0.471806 |
| Internal FVU | 168 | 0.453810 | 0.687488 |

The archive also retains 276 gate readouts and the measured health fields. These are historical training diagnostics. The baseline weights are unavailable in the audited roots, so paired held-out interpretability and causal comparisons remain unmeasured. The original plan and preflight results are preserved below.

**Production update, 2026-12-07.** The matched GPU preflights passed on RTX PRO 6000 (B0 job `54475489`, B1 job `54475490`). The researcher approved sequential production and a checkpoint-retention exception. The original implementation and storage findings below remain part of the experiment record. [Pinned preflight report](https://github.com/ntvinh2005/multimodel-ASPD/blob/8b0e182f5d7e3737901c4fe94ee46323cb136e55/docs/multimodel/results/aspd_v31_layer_masking_b_preflight.md)

## Production storage and recovery

Production uses one three-GPU allocation at a time. B1 depends on the successful completion and finalization of B0. Each arm trains from the same fresh initialization to 12,208 optimizer steps. The production policy changes checkpoint retention and keeps the training configuration, mask-generating stream and checkpoint-resume behavior from the qualified preflight.

The approved cleanup removed approximately 254.58 GB in two engineering-only full-resume bundles and 55.33 GB in two duplicate ledger copies. The original preflight measurement reports and the 500M checkpoint remain available. The post-cleanup audit measured 744,030,588,928 bytes of project storage and projected 1,107,161,243,302 bytes for sequential production under the Experiment B ceiling of 1,120,000,000,000 bytes. The scheduler launcher repeats the audit before each arm. The trainer also checks the projected project and filesystem usage before each checkpoint write.

At 10M, 25M and 50M, production retains diagnostics and checkpoint manifests. The full optimizer checkpoints rotate in two slots, preserving an available recovery checkpoint during each subsequent save. At 100M, the finalizer independently verifies the full checkpoint seal, retains the exact FP32 model shards with their own DCP metadata and manifests, and then reclaims that arm's rotating full checkpoints. The compact terminal weights are for evaluation. Exact optimizer resume is available through the full checkpoints during training. B1 finalization verifies the complete paired initialization and ordered anchor ledgers before sealing its weights.

**Original status: implementation and CPU regression verified. GPU preflight and production are storage-blocked. Scientific outcome: inconclusive.** No Experiment B training or evaluation measurements exist. The Workbench displays the measured storage audit and leaves the arm results unavailable. [Audit and Workbench payload](aspd_v31_layer_masking_b_assets/summary.json)

## Baseline provenance

The existing milestone diagnostic records optimizer step **12,208** at **100,007,936** accepted aligned anchor exposures. Its SHA-256 is `f608064ca4c073e3971c6c23e9f79c601f2a964932bd4b354984263da0946eba`. It refers to a historical checkpoint manifest with SHA-256 `8cbc2f4e4cbb1d3774894c90f73567ff38913097514f1e8cc0f9b319778474ea`. The recorded checkpoint directory and its COMPLETE marker are absent. The inspected project and checkpoint archive roots contain the diagnostic but no recoverable step-12,208 bundle. The reported exposure count alone cannot establish a restorable matched B0 or provide weights for held-out evaluation. The execution configuration therefore specifies **B0 and B1 from the same fresh seed 0 initialization**. The retained step-61,036 checkpoint and the step-13,000 records serve only as historical provenance. The latter supplies a nearby checkpoint-size estimate.

The implementation uses the historical v3.1 config by file SHA-256, its dataset manifest `a258974d21ceac3457529644be07459518fde7bc28501abde5c67e5e3719286f`, and alignment manifest `44e9301642275e6175124ed79e209b089d47f133cfc51a45079fd3c5301f685e`. The same pinned source models, tokenizers, 168 matrices and three-rank model-owned trainer are used. Adam, learning rates, z-score, native targets, normalization, ReLU, BatchTopK and AuxK come from the original config. B's separate execution contract fixes 12,208 steps and preserves the original 500M launch path and runs. [Experiment B run configuration](../../../configs/multimodel/aspd_v3/layer_masking_b_v1.yaml)

## Mask and exact resume

For model $n$, layer $\ell$ and aligned anchor $\alpha$, draw $M_{\ell,\alpha}^{(n)}\sim\mathrm{Bernoulli}(1-q_L)$ independently and change only the encoder read.

$$
\widetilde r_{p,\alpha}^{(n)}=
\operatorname{Concat}_{\ell\in\mathcal L^{(n)}}
\left(M_{\ell,\alpha}^{(n)}h_{\ell,p,t^{(n)}(\alpha)}^{(n)}\right).
$$

Both PRE and MID use the same mask at that model and anchor. B1 sets $q_L=0.05$ with zero fill and no rescaling. B0 sets $q_L=0$ and follows the original encoder input path. Both losses receive the unchanged captures. The encoder disables masking in evaluation mode. The primary objective is unchanged, $\mathcal L_{\mathrm{ASPD}}=\mathcal L_{\mathrm{internal}}+\mathcal L_{\mathrm{activation}}+\lambda_{\mathrm{AuxK}}\mathcal L_{\mathrm{AuxK}}$. The design adapts the per-token, per-layer Bernoulli intervention from fmxcoders while keeping the Multimodel ASPD decomposition and training recipe. [fmxcoders, §3.3 and Appendix A.1](https://arxiv.org/html/2605.09438v1)

A dedicated CPU generator is keyed by a fixed namespace, seed, zero-based completed optimizer step, natural pool ordinal and owner rank. Each draw is an anchor-by-layer Bernoulli matrix. No default CPU or CUDA RNG is consumed. Checkpoint resume restores the stream cursor, buffered pool, deduplication ledger, optimizer and completed step. Those coordinates reconstruct the next bit mask. The same parameter initialization digest and the ordered anchor digest for every shared training step are required for the paired comparison. The GPU preflight also requires exact per-bank gate-support equality across the three ranks, expected mask frequency for each owner, and equality of mask digests and parameter/Adam state on an uninterrupted and resumed update. The GPU preflight remains outstanding.

The exact exposure milestones are 10,002,432 (1,221 steps), 25,001,984 (3,052), 50,003,968 (6,104) and 100,007,936 (12,208). The rolling checkpoint pruner protects all four in both arms. Each saved milestone uses the original full-resume format. Existing model health checks and their checkpoint-and-pause behavior remain active. Normal milestone writes continue through the authorized 100M endpoint.

## Storage admission

The audit counted **953,860,976,640 B** across the known project roots, including shared HPC storage and the project roots on the second filesystem. The project-wide ceiling in `AGENTS.md` is **1,000,000,000,000 B**. Available space on the containing filesystem was 1,650,611,302,400 B. The project ceiling is the binding limit.

| Quantity | Bytes |
| --- | ---: |
| Project usage at audited snapshot | 953,860,976,640 |
| Headroom under the project ceiling | 46,139,023,360 |
| Analytical single-checkpoint FP32 weights and Adam tensor floor | 127,261,532,160 |
| Historical step-13,000 complete checkpoint size reference | 138,879,325,405 |
| Eight milestone checkpoints, analytical tensor floor alone | 1,018,092,257,280 |
| Two-arm preflight projection including staging reserve | 1,248,799,496,634 |
| Production projection from the same snapshot, including rolling and staging slots | 2,359,834,099,874 |

The analytical floor is 10,605,127,680 stored trainable parameters across the three owner states, including shared replicas, at 12 bytes per parameter for FP32 weight and two FP32 Adam tensors. It excludes recovery databases, manifests and temporary writes. This lower bound alone exceeds the ceiling even on an empty project footprint. The production projection uses eight protected milestones, two rolling/staging checkpoint slots and a 16 GiB additional reserve. The audit exited with code 2 and `STORAGE_BLOCKED`. Zero Slurm jobs were submitted and Experiment B used zero GPU hours. No historical artifact was removed or relocated. Execution needs a researcher-approved checkpoint retention or archival arrangement that satisfies the project ceiling, or a revised ceiling.

## Held-out evaluation and decision rules

The draft registry leaves the held-out pool, judge, sampling, causal budget, precision criteria and numeric acceptance margins unapproved. Final held-out outcomes remain closed. The available evaluation work is the existing FVU and feature evaluation infrastructure, the new optional compact coherence archive, and the Workbench exporter for sealed training records. A complete Experiment B held-out adapter and prospective execution for the two arms remain pending.

- **Faithfulness.** Reuse the document-split joint pools and evaluate unmasked weights by model, bank and matrix. Pair reconstruction FVU and native-logit effects on aligned documents. Report the positive direction for degradation and the prespecified noninferiority margins on both model-specific and aggregate endpoints.
- **Interpretability.** Use held-out balanced interpretation accuracy as the primary outcome and stratify shared gates and physical components by firing frequency and contribution. Blind arm identity, fix the sample sizes and evaluator budget, and keep matched negative documents separate from hypothesis formation. Calibrate the intruder evaluator with balanced position and order permutations on independent controls. Earlier biased/unvalidated results remain exploratory. Evaluate semantic coherence, polysemanticity and frequency-stratified Jaccard as diagnostics, with eligible-feature coverage and near-duplicate control.
- **Functional coherence.** The optional `retain_clean_active_anchor_readouts` setting retains signed raw, normalized, fixed-clean-normalization, relative sparse-code and binary-support changes for every observed clean-active gate-anchor pair in every single-layer zero arm. The archive preserves canonical anchor coordinates and document membership for both orders of aggregation. The optional canary records clean replay and BF16-to-widened-FP32 effect disagreement separately by stage. Relative-code cross-precision comparisons explicitly exclude reference-inactive clean entries and report that coverage. Qualification criteria are still required per stage and backend. Experiment A's failed normalized canary remains in the historical record.
- **Mechanistic evidence.** Use equal, frozen model-local and cross-model search budgets, independent candidate confirmation families, and matched active and norm controls. Compare structural yield separately from functional specificity, and report ablation and restoration success with independent-family uncertainty. A lower criterion would mix architecture-dependent structural recurrence with causal discovery yield.
- **Outcome classification.** A qualified primary semantic gain with faithful reconstruction and qualifying causal evidence is preliminary genuine interpretability improvement. A gain limited to masking robustness or coherence is robustness only. A qualified semantic gain with reconstruction degradation outside the frozen margin is a trade-off. A tight interval inside the prespecified practically negligible region with otherwise adequate coverage supports no measurable improvement. Inadequate coverage, evaluator qualification, precision, causal evidence or data yields an inconclusive result when it prevents adjudication. A single matched seed supports an initial within-seed comparison.

## Reproduction

Use the `audit_aspd_layer_masking_b` CLI to regenerate the storage check and the `export_aspd_layer_masking_b` CLI to publish a sealed Workbench summary. The launch template requires the same clean reviewed commit and the selected arm. It enforces the original training invariants and refuses admission after a failed storage audit. Production also requires both arm-matched three-rank preflight reports. The Workbench view is `?view=layer-coherence`. It shows the bundled status and can load a newer measured export from `layer-coherence/experiment-b/summary.json`. [Slurm template](../../../slurm/multimodel/aspd_v31_layer_masking_b.sbatch) · [Draft evaluation registry](../../../configs/multimodel/aspd_v3/layer_masking_b_evaluation_draft.yaml)

## Verification log

- The focused CPU suite of 67 tests passed using `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m pytest -q tests/test_multimodel_v31_layer_masking.py tests/test_multimodel_v3_2b.py tests/test_layer_functional_coherence.py tests/test_layer_functional_coherence_a1.py --tb=short`. The three-rank Gloo regression exercised both arms, exact shared support, preservation of clean captures, separated gradient routes, unmasked evaluation and a bitwise model/Adam/scheduler update after restoration. The only warning was the existing PyTorch CSR beta warning. This test used synthetic captures on CPU.
- After the held-out readout guard was added, the 16 focused masking and coherence tests passed again. Ruff, `git diff --check` and Slurm shell syntax checks passed.
- Production TypeScript and Vite checks passed. Chromium opened the actual storage-blocked release, verified unavailable training curves and the 100,007,936-exposure milestone row, and exercised the existing measured Experiment A and A.1 views.

## Bounded preflight storage exception

The researcher approved a small allowance above the project ceiling for Experiment B. The B-only preflight ceiling is **1,100,000,000,000 bytes**. Production still uses its existing storage and checkpoint-retention rules. At the measured baseline of approximately 798.59 GB, two preflight checkpoint slots and the existing staging reserve project to approximately 1,093.53 GB. The second arm's admission credits the first arm's checkpoint only after it verifies the matching successful preflight report and the retained checkpoint seal. Its measured files already contribute to project usage.

The allocation plan is one arm at a time on three B200 GPUs. Four optimizer steps per arm exercise a checkpoint and a repeat of the final step. The paired comparison requires identical initialization digests and accepted-anchor order, with shared gate-support agreement inside each arm. Production requires a separate feasible checkpoint-retention and recovery plan. This allowance does not accommodate all eight protected production milestones.
