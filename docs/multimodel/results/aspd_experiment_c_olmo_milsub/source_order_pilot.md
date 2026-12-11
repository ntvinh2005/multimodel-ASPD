# Experiment C related-source pilot

## Question and frozen comparison

The initial Experiment C continuation paused at step 833 with 6,823,936 unique aligned anchors. The effective dictionary sizes at the stopping diagnostic were approximately 122 for PRE and 227 for MID. The largest 1% of features accounted for 82.7% and 61.9% of firings. The historical three-model 500M run had effective sizes of approximately 2,144 and 1,796 at the corresponding early training point. The historical run used different source models, layer registries, and data, so this comparison motivates the investigation without identifying a cause.

Experiment C changed related-source provenance at update 673 after exhausting 551,278 Pile Wikipedia anchors. A two-pool replay at the step-833 checkpoint kept 1,843 general anchors in each pool and replaced its 205 related anchors. The largest change in the top 1% firing share was under 0.6 percentage points. This late-state test does not resolve whether the shift initiated or accelerated a change during training.

The two fresh pilots use seed 0, the same general stream, an exact 90/10 mixture and the approved two-owner ASPD configuration. The interleaved arm starts with both Pile Wikipedia and Wikimedia. The control uses Pile Wikipedia for all 1,000,243 related anchors through step 1,221. The arms differ in the ordering and proportions of related sources. The comparison estimates the effect of these source policies jointly.

The decision protocol was frozen before training. Qualification requires 10,002,432 unique training anchors, zero repeated exposures, a passing training receipt, and four independent 2,048-anchor validation pools. In each bank the median validation effective dictionary size must be at least 1,024, the top 1% firing share at most 0.50, and the top 10% firing share at most 0.80. Follow-up measurements preserve the earlier negative outcomes and the original preliminary behavioral qualification status.

## Numerical recovery from the AuxK memory failure

| Slurm job | Observed result |
|---|---|
| `54772659` | Interleaved preflight passed on two B200 GPUs. Step 4 sealed 32,768 unique anchors. The resumed next update was bitwise identical to the uninterrupted update. |
| `54774762` | Indexed pilot stopped during activation-loss backward after logging step 121 and 991,232 unique anchors. CUDA reported a 9.02 GiB request with 8.48 GiB free. The step-4 checkpoint remained recoverable. |
| `54774804` | Slurm cancelled the step-500 evaluation after its dependency failed. |
| `54779650` | The early FP32 AuxK canary passed on the frozen step-4 checkpoint on two B200 GPUs. One real 2,048-anchor validation pool was evaluated with a diagnostic mask of 2,719 dead features in each bank. The mask was applied in memory for the canary only. |
| `54780500` | The FP32 AuxK retry passed through step 500 and sealed 4,096,000 unique anchors with zero repeats. Both runs used the same ordered anchors on all common steps. Recorded losses agreed exactly before AuxK became active. At step 121 the revised GPU allocation peak was 69.04 GiB per rank, compared with 127.16 GiB for the interrupted attempt. |

| Early canary readout | Reference | MilSub |
|---|---:|---:|
| Indexed peak GPU allocation excluding Adam | 132.584 GB | 132.584 GB |
| FP32 AuxK peak GPU allocation excluding Adam | 42.896 GB | 42.896 GB |
| Largest relative loss error | 1.50e-7 | 1.34e-7 |
| Largest relative gradient error | 3.33e-4 | 3.34e-4 |

The admitted alternative evaluates the same AuxK objective and uses the original indexed gradient support. Training still uses the natural dead-feature state, the original threshold, and the existing loss and gradient routes. Real-pool parity for the modified execution was required before resuming from step 4. The measured canary memory excludes optimizer state and its time excludes optimizer updates.

The step-500 retry used commit `8370482e0d204b6efe87c382aa11e1f59439974c`. Its recovery manifest SHA-256 is `845a27408239d9d4f397e070bef9e06b157e1e6ef8f6d9be6eafdc68d913b5bc`. The training report recorded 1,509 anchors/s during the timed steps and a 138.77 s checkpoint save. The Slurm runtime of 55m45s also includes startup, verification and storage scans.

## Interleaved gate trajectory after step 500

Slurm job `54787295` resumed the sealed step-500 checkpoint after the native AuxK canary `54780501` passed with natural dead-feature masks. Diagnostics are recorded after a step and refer to the gate state used during that update.

| Logged step | PRE effective size | MID effective size | MID top 1% share | MID top 10% share | Gate failure streak |
|---:|---:|---:|---:|---:|---:|
| 513 | 1,145.4 | 1,271.8 | 29.32% | 68.53% | 0 |
| 577 | 1,099.2 | 937.6 | 33.57% | 79.09% | 1 |
| 641 | 1,141.2 | 220.3 | 65.96% | 99.79% | 2 |
| 705 | 892.9 | 91.6 | 90.99% | 100.00% | 3 |

At step 641 MID still averaged 32 positive firings and 6,451 positive candidates per anchor. Its selected gates were concentrated among a smaller fraction of the dictionary. The drop occurred under the smoothly interleaved related-source policy, before the original run's source transition at update 673. The abrupt transition is therefore unnecessary for this failure mode. The result leaves open which aspects of source composition, optimization state, or data order led to the concentration.

### Stop decision

The monitor paused training for three consecutive gate failures. It sealed step 705 with 5,775,360 unique accepted anchors and zero repeats. The report records `PAUSED_HEALTH_REVIEW` and Slurm records `FAILED 1:0`, the expected exit for this health stop. Source-weight checks passed for both ranks. The checkpoint's `COMPLETE` digest matches its manifest SHA-256 `cd4ed2e37ffdf8fe7fe3021e7e8d0f16efa9c210a2a66115d2a53329b7eb5f06`. The training stop report SHA-256 is `1be6998f319c9570e695a83f9465e5262c6a980be4266055fcaa28a4b08cb41d`.

The researcher requested that the investigation stop on failure. Held-out evaluation jobs `54787299` and `54790880`, Pile preflight `54788545`, and Pile canary `54788550` were cancelled before allocation. The Pile control has no measured outcome. The step-705 concentration is measured on training pools. Main training was not submitted.

### Suspected causes

- **Competition within MID.** At step 641 positive candidates still covered roughly 6,451 of 8,192 features and the gate selected 32 positive entries per anchor. Firings concentrated sharply in a small set of IDs. This supports a competition or optimization-feedback explanation. It leaves the initial trigger unresolved.
- **The original three-model training run differs from the OLMo pair.** Experiment C uses two closely related OLMo models and places O in PRE, while the historical run used three distinct models and placed O in MID. Similar source representations and different bank targets may change the pressure on shared MID gates even with the same gating architecture and optimizer settings. This comparison does not isolate either difference.
- **Related-source composition remains open.** The interleaved pilot experienced collapse without the original abrupt switch. It used mostly Wikimedia related anchors. The cancelled Pile control leaves source composition and training order unresolved as explanations for the timing and severity.

The FP32 AuxK repair addressed a separate allocator failure. The step-4 and step-500 canaries passed the frozen loss and gradient criteria. They bound local numerical errors on the measured pools. They do not identify the cause of a training trajectory change.

## Expanded corpus capacity

CPU job `54771563` completed in 2h27m21s. The compiled streams contain 450,006,281 accepted general training anchors and 50,000,922 accepted related training anchors. This exceeds the 500,006,912-exposure requirement by 60 general and 231 related anchors under exact cumulative 90/10 allocation. The capacity receipt SHA-256 is `8e6a5295c900233036dea04bf2726f8c140d74223f045447899896f2f3d17a96`. The compiled stream remains a candidate. The failed pilot prevents promotion.

## Verification

- The FP32 admission release passed 53 focused CPU tests in `test_multimodel_experiment_c_b200.py` and `test_multimodel_experiment_c_source_mix.py`.
- The Workbench passed all 85 tests and the production build. The built interface was not reopened in a browser for this report.
- Final Slurm queue inspection found no running or pending Experiment C jobs.

## Pile-only related-source follow-up

The 90/10 control ran as Slurm job `55216443` on two B200 GPUs at execution commit `c7855ce234bad6c9279b1683f1393812b3a8a161`. All related training anchors came from the prepared Pile Wikipedia stream. The general stream, model revisions, L7–L14 coverage, physical registry, optimizer and health thresholds followed the existing OLMo preparation. Exact-resume preflight passed at step 4. The native-pool FP32 AuxK parity checks passed at both steps 4 and 500.

| Diagnostic step | PRE effective size | MID effective size | MID top 1% share | MID top 10% share | Gate-failure streak |
|---:|---:|---:|---:|---:|---:|
| 513 | 1,106.5 | 964.5 | 34.88% | 75.08% | 1 |
| 577 | 1,119.2 | 1,224.8 | 29.50% | 70.54% | 0 |
| 641 | 1,009.9 | 952.7 | 33.14% | 77.61% | 1 |
| 705 | 1,002.7 | 229.7 | 64.75% | 99.91% | 2 |
| 769 | 223.6 | 127.0 | 80.91% | 100.00% | 3 |

At step 769 the health monitor stopped the run after three eligible alerts. PRE's top 1% share was 66.02%. The run reached 6,299,648 unique aligned anchors with zero repeats, and both frozen source digests matched their initialization. Slurm reported `FAILED 1:0` after the trainer requested its recoverable health stop. The verified step-769 checkpoint remains available for diagnostics. The 10M validation stage was not reached.

The Pile-only control reached its stop 64 steps later than the interleaved arm and still experienced severe MID concentration. This comparison rules out a requirement for Wikimedia examples in the related portion of these two runs. It does not isolate the initiating training dynamics. The Pile-only control did not qualify for production continuation. The candidate 500M related stream also fails the byte-prefix check against this control's related stream.

| Artifact | SHA-256 |
|---|---|
| Step-769 checkpoint manifest | `3ab2ce888796ea02ed77ff9b6f03b49f807568d843dca2d38b998bc42e29a82a` |
| Step-769 health review | `db744b2495180fe20fd5912e0b8d9833f4717ce782ba7a13aee14e580d9ae6b5` |
| Step-501–769 metrics | `a631182e9258a58468e64cd6a71af1e82784e102ed74645497c5febdc9634c17` |
| Step-4 AuxK receipt | `17b157794c361a6cca4d737651c65dcc587f029dda42a3cbe7db922e0c100005` |
| Step-500 AuxK receipt | `d13b4b16c2117cf3f4a19e4467c23685795794081772a8ece9b7eee217c12e04` |

Raw artifacts are under `experiment-c-olmo/training/job_55216443_pile_control_1221` and `job_55216443_pile_control_evidence`. The final-stage storage admission projected 1,438,654,722,048 bytes under its pilot-only ceiling of 1,450,000,000,000 bytes.
