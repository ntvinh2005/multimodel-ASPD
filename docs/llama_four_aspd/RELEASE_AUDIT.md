# Release audit

## Provenance and decisions

This release starts at `6fb42968e656f7b9d804e11911bd24abc6e4dfff` on the reviewed four-model preparation branch. The historical behavioral screening executed `00b781ebbaf96488f7471cb4936a37294de22af7`. Use the release branch tip and record its exact commit in new run manifests and reports. [Preparation](../multimodel/results/llama_four_em_preparation.md) · [Screening](../multimodel/results/llama_four_em_screen_results.md)

The historical 500M model-owned pipeline supplies the native capture, physical reconstruction and checkpoint primitives. The full-UAB and reference-star paths supply the dense and multi-target mathematics. The Gemma studies motivate monitoring for gate concentration and packer drift; their outcomes are not estimates for Llama. The Gate Collapse investigation, Delta-ASPD calibration and the Gemma UAB progression supplied the failure modes explicitly addressed in this release. [Historical 500M design](../multimodel/aspd_v3_500m_main_preparation.md) · [Delta-ASPD](../multimodel/results/aspd_experiment_d_gemma_meditron/delta_aspd.md) · [Gemma UAB continuation](../multimodel/results/aspd_experiment_e_gemma4_em/uab_100m_resume.md)

The release uses PRE Q/K/V and MID O/Gate/Up/Down, per-anchor L2 activation reconstruction targets, detached binary physical support, balanced owner weights and Stage B feature-axis z-score. It adds the four-owner production loop, a separate calibration command, fully initialized Adam state for DCP and an explicit sparse-phase transition. The first real study still needs an empirically selected layer window and independent behavioral qualification. The released L12–L19 window, 75/25 fresh index allocation, and 80/5/5/5/5 corpus mixture are explicitly provisional. The defaults give applicants a runnable starting shape without treating these choices as empirically selected.

## Corrections checked

- The sparse readout consumes mean plus three reference contrasts. Reconstruction of the original four coordinates is possible before sparse projection.
- Cross-model Delta uses the same reference physical matrix input and three independently calibrated target-minus-reference targets. The reference receives one native internal and activation objective contribution plus the negative sum of the three Delta derivatives.
- Empty energy groups retain a zero slot in the equal six-way Delta bank average. Matched nonzero groups do not gain weight from an unresolved pair. Pure model activations cannot create a native weight Delta.
- Index ties use deterministic cutoff selection; a zero score never counts as a firing. Active gates are continuous for activation and detached binary for the physical factors. Orthogonal write-vector gradient projection and unit-norm restoration are separate.
- Normalization moments and the frozen bus persist across model-only evaluation and exact restart. DCP serial assignment is collective. Corrupt payload verification and a zero-update transition checkpoint protect the optimizer trajectory.

## CPU evidence

See [Testing](TESTING.md) for commands and exact measurement definitions. The initial synthetic `torchrun` exercise ran two dense updates, restarted, ran three sparse updates, wrote a snapshot and evaluated that snapshot. A loopback sandbox error initially blocked the launch. The approved CPU-only environment allowed the same command.

The final combined CPU regression ran 26 tests in 40.29 seconds. All passed, including four-owner Gloo, historical UAB/Delta/anchor alignment, corrupted tensor shard rejection, frozen Stage A interface, and exact sparse next-update replay. The independent FP64 indexed rank-one forward comparison had maximum absolute error 5.551e-17. The finite difference error was 9.931e-12 and the bounded BF16 forward error 3.741e-4. Across the four end-to-end comparisons the largest FP32 absolute difference was 4.883e-4 and the largest relative difference using denominator floor 1e-5 was 1.490e-3. These maxima span scalars, gradients and Adam slots of different scales. The test applies absolute and relative tolerances per value. Checkpoint replay, private normalization buffers and the bus used exact equality in the synthetic test.

## Review follow-up

The original release verified model snapshots and trained synthetic owners through different loading paths. For real training the loader appended the target directory name twice, so a verified `medical/` directory became `medical/medical/` at PEFT load time. Verification and training now share the same exact-path load and safe merge. The regression builds four tiny local checkpoints, including three distinct real PEFT rsLoRA adapters. It exercises the production loading branch for all four owners, checks the exact three paths, compares independently rounded BF16 updates, and confirms that the base remains unchanged. Tiny snapshots are test fixtures. The public 8B assets were not loaded in this follow-up.

Corpus schema 2 records the exact normalized substring exclusion policy, exclusion-file digest, and number of distinct phrases. Straight quotes, curly quotes and compatibility punctuation were exercised. Blank and invalid exclusion lists fail before processing. Schema-1 production corpora need rebuilding. The guard covers literal normalized text and does not detect paraphrases on its own.

The trainer records periodically sampled physical-factor gradient norm ratios and cosine while keeping the calibrated Delta coefficient fixed. Entirely unresolved calibration energies create an explicit zero-coefficient warning. The summary joins all four owner logs, retains training and held-out trajectories, and computes each target’s relative Delta error and cosine from combined sufficient statistics. Window localization now implements both target-to-reference and reference-to-target swaps. A tiny CPU fixture verifies both intervention signs and exact parameter restoration. L12–L19 remains provisional.

Real training now requires all project storage roots to be declared. Admission reserves startup peak, including overlapping recovery writes, rechecks project usage before each write, and verifies the configured destination project quota on Lustre. The 1 TB experiment policy remains separate from filesystem free space and group quota. The portable estimator exposes a read-only fresh-run storage check.

### Follow-up execution evidence

The combined CPU suite passed **33 tests**. A separate end-to-end four-owner CPU pilot ran two dense and three sparse updates with **60 exposures**. It calibrated separately, stopped after the first sparse update, resumed from verified recovery, produced a model-only snapshot, and evaluated that snapshot. The summary contained complete training and validation events across all four owners and distinct held-out Delta metrics for Medical, Finance and Sports. The final training probe returned a weighted Delta/internal gradient norm ratio of 0.13479 and gradient cosine of 0.29801. These values are test-fixture diagnostics and supply no evidence about learning on the Llama models.

## Real-model evidence and unexecuted checks

No scheduler workload, GPU inference or training, native localization, large dataset processing, or deployment was launched in this release task. Historical measurements came from the archived studies. GPU acceptance still requires native snapshot and merging verification on the mentor hardware, reduced and full-capacity NCCL parity and memory qualification, a mutually reviewed immutable corpus and localization cohorts, checks of complete checkpoint replacement under storage quota, and held-out model organism confirmation. The branch does not provide qualified behavioral replay KL or causal discovery results for these Llama checkpoints.
