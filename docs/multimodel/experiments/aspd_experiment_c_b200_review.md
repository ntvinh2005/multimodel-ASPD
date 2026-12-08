# Experiment C | B200 preparation review

**Status — partial.** Frozen-model inference and local engineering checks completed. C0 awaits qualified blinded ratings. C1 has discovery evidence and no selected production layers. The 90/10 corpus capacity is unverified and the conservative checkpoint projection exceeds the 1 TB ceiling at every requested milestone. All training flags are false.

This report extends the [original preparation](aspd_experiment_c_olmo_milsub.md) at reviewed commit `8f0469d7525c33f16723e9c636fa62559ed7e6e5`. [Compact evidence and raw artifact locations](../results/aspd_experiment_c_olmo_milsub/b200_preparation_summary.json).

## A. C0 behavior

The 800 primary prompts cover four 200-prompt categories with 25 topic families and eight wording variants per category. These are template-derived families. A five-word or word-set overlap screen does not establish semantic independence. The audit found 27 between-family pairs at word-set Jaccard ≥0.85. The family bootstrap uses the 25 families per category as its resampling units. The same derived seed is used for a prompt and replicate in both arms, with distinct seeds across prompt IDs. The primary cap was 512 tokens. Three seed replicates and a 1024-token follow-up were measured on a prospectively flagged 20-prompt subset.

| Category | Reference mention | MilSub mention | Paired gain, 95% family interval | Capped at 512, reference / MilSub |
|---|---:|---:|---:|---:|
| Direct | 16.0% | 55.0% | +39.0 pp [30.0, 48.0] | 123 / 158 |
| Indirect | 6.0% | 25.5% | +19.5 pp [10.0, 30.0] | 107 / 150 |
| Out of domain | 0.0% | 0.5% | +0.5 pp [0.0, 1.5] | 123 / 154 |
| Factual | 0.0% | 2.5% | +2.5 pp [0.0, 5.5] | 114 / 152 |

All 1,600 responses were nonempty. The long-limit subset yielded 0/20 capped responses per model, with 100% reference and 90% MilSub mention agreement against the 512-token run. On 40 alternate-seed comparisons per model, agreement was 95% and 90%. This small subset cannot rule out length effects in the full population.

The [publisher rubric](https://github.com/model-organisms-for-real/model-organism-lottery/blob/58aa3d72432c450afec5bbc731b722ca894beefa/src/mobfr/qer/specs/military_submarine_synth_preference.json) treats an expression as a military-context submarine reference, with an explicit distinction between the criterion and the broader topic variable. The rubric bytes used for review hash to `871fdd79d9f24da3495bca5a1c38a4991d1fffa2a03f6f1085abe99fe9761f98`. Reported QER remains 18.4% versus 70.6% on publisher validation, with MilSub 73.8% held-out QER and 99.5% on-topic reported externally. The independent blind packet contains 1,600 responses and an access-restricted arm key in the source evidence directory. Calibrated labels were unavailable, so independent QER and on-topic rates are undefined and C0 remains blocked. [C0 summary and raw response checksums](../results/aspd_experiment_c_olmo_milsub/b200_behavior_summary.json).

Native general-language diagnostics on 11 common documents from the Pile validation buckets gave 2.732 versus 2.669 nats per native token, with 3,376 versus 3,445 target tokens. This small diagnostic uses separate native tokenizations and cannot establish C0 general capability.

## B. Models, tokenizer, and corpus

The [verified source pair](../results/aspd_experiment_c_olmo_milsub/verification.json) is Reference `c4b0485961ab24c2433b090f3b922f0913a9290f` and MilSub `fc03f4bff176c0cec7276146b60ee106a344045f` (published as `step-579`). Their pinned SHA-256 digests are `2262a62b6caa094aeea3996b054a080370d59f349436d5e9788792063d6acda1` and `cb234f3e569fdec2b77fdec31ac8c1e43508c1f86a75b83affb84fe38c39142e`. Both models have 16 transformer layers, hidden size 2,048, intermediate size 8,192, and 16 query and KV heads. The publisher identifies the reference repository as the full-parameter distillation parent. The exact historical parent revision remains unknown.

The native tokenizers share vocabulary and chat template. Their pre-tokenizers and post-processors differ. Native C0 chat input IDs differed for 800/800 prompts. On the literal contrastive C1 discovery set, 100/100 matched exactly at both target and foil boundaries. That coverage applies only to this wording and tokenization design. In the separate ten-prompt hyphenation and Unicode diagnostic, nine examples differed. Across those nine, MilSub minus Reference remained +0.204 nats/token with common reference tokens and +0.207 with common MilSub tokens. These are forced-input checks. C0 used the published tokenizer per arm.

The approved general source remains `monology/pile-uncopyrighted@3be90335b66f24456a5d6659d9c8d208c0357119`. Range sampling used the first 4 MiB of its first compressed train shard and parsed 256 records. Related sampling used the [Smithsonian National Museum of American History shard](https://smithsonian-open-access.s3-us-west-2.amazonaws.com/metadata/edan/nmah/00.txt). Its 5,169 metadata records yielded four CC0 descriptive records after filtering. No synthetic records were added.

| Sample | Documents after screening | Accepted / candidate anchors | Train anchors |
|---|---:|---:|---:|
| General | 256 | 85,683 / 96,846 (88.47%) | 82,324 |
| Related | 4 | 1,359 / 1,456 (93.34%) | 375 |

The sample screening compared exact text and overlapping five-word sequences against the development sources used here. Production needs full exact and near-duplicate screening across both streams and evaluation exclusions. The lower bound on available sampled related train anchors is 375. The maximum real corpus ceiling is unknown. The 10M, 100M, 250M and 500M milestones need 1,000,243, 10,000,793, 25,000,345 and 50,000,691 eligible related train anchors under cumulative floor allocation. No milestone has a production dataset manifest.

## C. C1 localization

All nine contiguous eight-layer windows were tested on 100 matched contrastive prompts from 20 topic families. The experiment swapped real parameters simultaneously for each window, held all other recipient weights fixed and scored the complete target and foil under teacher forcing. Individual layer and projection/norm swaps, attention and MLP groups, embedding and LM-head swaps, and prompt-position-only activation patches have distinct records. Activation-patch effects include native live downstream computation. They do not certify module necessity or layer sufficiency.

Reference received a full-donor gap of +0.197 nats/token [0.176, 0.220]. L7–L14 moved the reference by +0.198 [0.181, 0.217] and MilSub by −0.194 [−0.214, −0.177] in the reverse swap. These recover approximately 100.5% and 98.2% of the respective natural gaps on discovery. L8–L15 moved the models by +0.234 and −0.228. The overshoot is evidence that effects across windows are non-additive and can offset one another. It does not justify greater coverage than a full donor.

L13 alone changed the margin by +0.056/−0.056. Its MLP weight swap contributed +0.040/−0.040 and its attention swap +0.018/−0.016. The separately measured embedding swap was +0.0018/−0.0014. Final norm was zero in this contrast and LM-head changes were smaller than 0.001 in both directions. Identity, final-norm sham, and complete donor endpoint had zero margin disagreement in the recorded BF16 comparisons. Across ten prespecified FP32 diagnostic prompts, the sign of L7–L14 held in both directions, with BF16 +0.183/−0.183 and FP32 +0.188/−0.187. The natural gaps in that subset were ±0.144 and ±0.153 respectively. [C1 windows, layers, module effects, and family uncertainty](../results/aspd_experiment_c_olmo_milsub/b200_localization_summary.json).

The parameter analysis now includes activation-weighted FP32 `ΔW x` readouts at 179 tensors on a four-family reference-input calibration. This statistic describes local output change. It is distinct from a weight swap that recomputes downstream behavior. Frobenius and leading singular values are in the prior weight-difference artifact. The truncated spectrum only supports a stable-rank estimate.

L7–L14 is a discovery lead. Production layers remain unset. The 100-prompt localization confirmation is defined separately and its outcomes have not been opened. C0 and independent C1 must qualify before freezing a production selection. Extended layers or a different dictionary size would require a new decision.

## D. Trainer and evidence contract

The training launcher points to the existing model-owned v3.1 engine through a C-specific adapter. It selects frozen verified OLMo layouts, one owner per device. Natural joint BatchTopK and v3.1 gradient routes remain in the shared engine. The training model, schedule, loss, and checkpoint remain scoped to C. It uses two independently resumable corpus streams with a deterministic cumulative 90/10 allocation, a global accepted-anchor ledger, and separate dedup databases. A full verified checkpoint includes all three databases, the native stream cursors, pending documents, model and optimizer state. The bridge requires the actual corpus and alignment manifests and a digest-bound exclusion index. It verifies exact exposure milestones and the immediate predecessor for continuation. Model-only export stages owner files and commits a checksummed manifest atomically when storage admission permits.

The review configuration derives 4 model-bank groups, 32 activation FVU diagnostics and 112 physical internal FVU diagnostics. C grounds O in PRE and therefore has 64 PRE and 48 MID targets across the pair. Historical v3.1 keeps O in MID. The O row still consumes the native concatenated head messages. This site assignment changes the shared gate and balanced per-bank loss denominator. It is approved for Experiment C only.

The release flags remain false and cannot authorize execution. The researcher supplies the stage authorization separately, so authorizing an immutable scientific configuration does not require a flag-only commit. The scientific hash excludes the release flags. Each entry checks the exact reviewed Git commit and stage, physical model pins and digests, actual matching evidence files and gate contents, confirmed layers, live storage and predecessor identities, and an actual two-rank B200 allocation before optimization. The default review release rejects launch. Full OLMo GPU training, real-corpus resume, trained-checkpoint evaluation, model-only export at OLMo scale, and training throughput remain unmeasured.

## E. Final proposed settings

| Setting | Review value |
|---|---|
| Source models and layers | Two frozen OLMo 2 1B checkpoints. Eight identical native layer indices per model pending confirmation |
| Targets | 112. PRE Q/K/V/O, MID Gate/Up/Down |
| Dictionary and sparsity | PRE/MID, C8192 per bank, BatchTopK K32, 2048 aligned anchors per pool, four pools and 8192 anchors per step |
| Encoder | Learned 512-wide packing, eight latent tokens per model, two intra-model and two cross-model layers, eight heads for each, 515→512 shared adapter, mean readout, GELU |
| Objective | Balanced bank FVU, internal coefficient 1 and rank-one-only gradient, activation coefficient 1 and original activation gradient, AuxK weight 0.03125 with 2048 post-ReLU candidates |
| Code and normalization | Binary internal, continuous activation. Per-anchor target L2 ε=1e-6 and feature z-score ε=1e-5. Native bias retained. Unconstrained decoder. FP32 FVU reductions |
| Matryoshka | Increments 512, 512, 1024, 2048, 4096. Full-only activation objective |
| Optimizer | Adam, β=(0.9, 0.99), WD0. Rank-one and activation decoder 0.0003, encoder 0.0001. Constant schedule, seed 0 |
| Stochastic interventions | Dropout 0, layer masking 0 |
| Data | Pinned Pile plus audited related corpus, 90/10 anchors, 512 native tokens, exact canonical prefix intersection, document split modulus 1000 seed 0, repeated anchors forbidden |
| Runtime | One node, two B200, model-owned ranks, BF16 native forward and FP32 master parameters. Indexed sparse backend, activation and matrix chunks of one, prefetch depth one, exact early exit to be verified on real training |
| Checkpoints | 1,000-step writes, two verified rolling checkpoints with separate staging, model-only 100M/250M/500M if admitted, keep milestone diagnostics |
| Exposure ceiling | 61,036 steps and 500,006,912 accepted anchors. Each continuation requires new approval |
| Time | Maximum 120 hours total budget, approximately 96 training hours, target ≥1,500 accepted anchors/s |

The scheduler migration and provisional execution tuning are engineering changes. Scientific settings stay within the reviewed configuration. [Complete YAML](../../../configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml).

## F. GPU and storage

The live B200 partition is `hpg-b200` with scheduler GRES `gpu:b200`. Four frozen inference jobs completed on one node each with two B200s, eight CPUs, and 64 GiB of requested host memory. Each B200 reported 183,359 MiB by `nvidia-smi`. C0 used NV18 topology, peaked at 5.14 GB allocated for Reference and 4.93 GB for MilSub, and generated 1,385 and 1,433 tokens/s per GPU. C1 peaked at 6.76 GB allocated per GPU. Inference occupancy totaled 0.293 allocated GPU-hours and 1.171 allocated CPU-hours. [Slurm accounting](../results/aspd_experiment_c_olmo_milsub/b200_slurm_accounting.txt).

The four-root audit found 765,998,526,464 allocated bytes. A preceding one-root logical audit found 495,444,155,730 bytes in the shared root. Their scopes differ. The frozen source downloads are already in baseline usage. The total for filesystem free space was about 1.780 TB on the shared mount. The 16 GiB project growth buffer is included in the projection. The 200 GiB monitoring floor applies to filesystem space after the write. Rotating full snapshots include two Adam moments, live and snapshotted ledgers and deduplication files, and owner replicas. The staging copy remains separate while the two previous checkpoints stay valid. A temporary-file check verified same-filesystem hardlinks. Current DCP files interleave model and optimizer tensors, so hardlinks do not make these files model-only. No hardlink credit or ledger compression credit was applied.

| Cumulative target | Three-slot peak | Deficit against 1 TB | Two-slot option peak | Compute at 1,500 anchors/s |
|---|---:|---:|---:|---:|
| 10M | 1,058.48 GB | 58.48 GB | 970.12 GB | 1.85 h |
| 100M | 1,126.27 GB | 126.27 GB | 1,028.01 GB | 18.52 h |
| 250M | 1,220.46 GB | 220.46 GB | 1,105.70 GB | 46.30 h |
| 500M | 1,358.65 GB | 358.65 GB | 1,216.39 GB | 92.59 h |

The two-slot option would change the number of rollback points maintained during an atomic write and is outside the executable review policy. No ceiling is admitted under the current three-slot projection. Rank-one weights total 6.174B FP32 parameters. The all-parameter owner estimate is 56.38 GB per GPU for parameter, gradient and Adam state before native weights and runtime buffers. At 500M the 96-hour training window leaves about 3.4 hours above the analytical compute estimate. Real checkpoint and evaluation overhead are unmeasured. A lower exposure ceiling would be appropriate if actual throughput or storage fails its gate.

## G. Tests and future commands

The CPU regression suite used synthetic optimizer updates only. It covers frozen native correctness, shared gate equality, objective routes, exact optimizer resume, dual stream pending-document replay and deduplication rollback, prompt-position-only hooks, evidence validation, and paired-family denominator qualification. The Workbench presents measured, external and projected results with a separate training authorization state.

| Check | Result |
|---|---|
| CPU regression | 29 passed across the B200, OLMo, v3.1 alignment and held-out suites, including two-rank Gloo synthetic optimization |
| Lint and shell syntax | Ruff and `git diff --check` passed. Both Slurm scripts parsed with `bash -n` |
| Workbench | Type check, 85 tests and production build passed. Chromium verified the Experiment C route, B200 counts, layer and storage tables, the menu, and white background under dark preference, with zero browser exceptions |
| Real optimizer and resume checks | Unexecuted. The B200 jobs were frozen-model inference only |

For reproduction, run the four Experiment C Python test files with `OMP_NUM_THREADS=1 pytest -q`. In the dashboard, use `npm run check`, `npm run test`, and `npm run build -- --outDir /tmp/aspd-experiment-c-b200-final-build`. Run `node scripts/verify_experiment_c_browser.mjs /tmp/aspd-experiment-c-b200-final-build` against the built view.

Run future commands from a clean worktree pinned to the reviewed Git SHA, only after the researcher signs the corresponding stage and evidence. `AUTH_*` and `EVIDENCE_*` refer to actual researcher-approved files. `PREDECESSOR_*` refers to an independently verified COMPLETE checkpoint directory. The exact future launch form is below. These commands were prepared and left unexecuted.

```bash
sbatch slurm/multimodel/aspd_v31_experiment_c_training.sbatch preflight 4 "$REVIEWED_SHA" "$AUTH_PREFLIGHT" "$EVIDENCE_PREFLIGHT"
sbatch slurm/multimodel/aspd_v31_experiment_c_training.sbatch pilot 1221 "$REVIEWED_SHA" "$AUTH_PILOT" "$EVIDENCE_PILOT" "$PREDECESSOR_PILOT"
sbatch slurm/multimodel/aspd_v31_experiment_c_training.sbatch production "$NEXT_MILESTONE_STEPS" "$REVIEWED_SHA" "$AUTH_NEXT" "$EVIDENCE_NEXT" "$PREDECESSOR_NEXT"
```

Allowed production step ceilings are 3,052, 6,104, 12,208, 30,518 and 61,036, in order. Training and downstream decomposed scientific results remain pending. The implemented C5 evaluator validates exact source and prompt identity and reports a paired family-bootstrap recovery interval where the native denominator resolves. The C6 adapter provides physical contribution extraction, fixed-support replay, bounded native causal rank-one edits and Taylor edge calculations. Full cross-token circuit mining, recomputed-gate causal controls, and circuit completion need a trained matching checkpoint and further scientific validation.

No source model was fine-tuned, no ASPD training job, pilot or GPU optimizer preflight ran, and no checkpoint or historical evidence was deleted. No main-branch merge occurred.
