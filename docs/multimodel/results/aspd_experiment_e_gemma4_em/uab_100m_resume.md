# UAB continuation from 50M to 100M

The researcher requested queuing the next continuation after the 50M run finished. This bounded follow-up uses 100,007,936 cumulative accepted anchors at update 12,208. The source is the full job 56099551 checkpoint at update 6,104, with 50,003,968 unique anchors. The source report and held-out run passed, and the complete marker matches SHA-256 `db17c59547c7a7415608407eb76f9dd4eef2ffda997b22d7f259f957fa215864`. The [resume contract](../../../../configs/multimodel/aspd_v3/experiment_e_gemma4_uab_100m_resume.json) pins those receipts and the inherited transition, replay and indexed AuxK evidence.

Both native sources, optimizer and scheduler, frozen UAB bus, gate thresholds, rank-one factors, random states, stream cursors, queued BatchTopK pool, and exact exposure ledger continue from the verified checkpoint. The 90/10 corpus, ordered alignment certificates, shared and Delta partitions, Dual-K, and training objectives are unchanged. The first new update is 6,105. The temporary reconstruction-only pause exception for the previous 50M diagnostic ends at that boundary. The usual health pauses remain active for this continuation.

The four validation pools match the 4.2M and 50M evaluations. The held-out 50M run passed dictionary health, with activation/internal FVU of 0.4834/0.4042 at PRE and 0.6298/0.5928 at MID. The measured delta error improved at MID and worsened at PRE versus 4.2M. A successful 100M training completion will write a full recovery checkpoint and compare both quantities on the same pools. This comparison uses different exposures on the same training trajectory.

The job requests two B200 GPUs for up to 14 hours. Based on the 50M sparse update times, the additional training should take about 9.2–10.2 hours, plus setup, checkpointing and validation. The storage gate requires a separate verified write for the new checkpoint and preserves the 50M recovery point. The project retired 93.56 GB of optimizer and rank-one payload from the superseded step-1,281 UAB checkpoint and 28.86 GB of rank-one payload from an older paused DA3 pilot. Encoder/decoder tensors, logs, reports, original manifests and file-level SHA-256 receipts remain. The workflow remeasures project storage before training and before any new checkpoint.

## Terminal training result and evaluation receipt repair

Job 56156867 completed all 12,208 updates with 100,007,936 accepted anchors and zero repeated exposures. Its benchmark report passed, and the terminal checkpoint manifest SHA-256 is `7321debec38075474ab043996b39aa51e477e4af26f3881128e595656b103aa5`. Slurm reported exit code 1 from the held-out stage, which stopped before its GPU forward pass.

The active AuxK canary passed for both owners. Its largest recorded relative loss error was `1.61e-7`, and its largest recorded parameter-gradient relative error was `7.80e-4`. Both checkpoint owners at 50M and 100M bind the same canary SHA-256 `cea8f7c39ee1b760540bec4f16a3a68d03ec4fb8a94bf6a93695aa13fb6657a8`. The 50M held-out receipt had already qualified this exact inherited canary. The original 100M evaluator instead compared the canary's original commit `a42d574` with the 50M training commit `b45c131` and rejected the receipt.

The repaired evaluator verifies inheritance through the checksum-pinned 50M held-out receipt and validates the terminal owner metadata. It permits evaluation by a successor commit only for the exact sealed 100M benchmark, checkpoint and evidence. It records the training and evaluation commits separately.

The local `--check-only` path passed with the actual immutable artifacts. Nine focused CPU regressions passed, including rejection of a mismatched source, checkpoint, canary or run evidence. At that point, held-out GPU metrics and circuit measurements were pending. The checkpoint and original failed job outputs were preserved.

For the eventual evaluation, use the same frozen four-pool population with the repaired evaluator. Omit `--check-only` only within an authorized allocation of two B200s. Use the original `uab-admission-56156867/evidence.json` and `job_56156867_pilot/benchmark_report.json` as inputs and write to a new path. The full evaluator runs in evaluation mode and reloads model tensors without restoring optimizer state. If held-out fidelity qualifies, circuit discovery should start with a prespecified behavioral contrast, held-out contexts and matched random-component controls.

## Measured 100M held-out results

Evaluation-only Slurm job **56243205** completed on two B200s in **1m50s**, with exit code 0. The evaluator commit was `b94620d9d2fb41f527df8ada794dacfb916bb9a3`. The result file `uab-heldout-100m-eval-56243205.json` has SHA-256 `663b646dc4ccb3cbdb1d930b744e5085dffb5a14bbb1b1f170537e8d2ba14460`. Both checkpoint and AuxK hashes match the reviewed evidence. All four ordered anchor pools and document sequences match 50M exactly. The four pools contain 8,192 anchors across 28 documents and both domains. The read-only job performed no optimizer updates.

| Held-out metric | PRE at 50M | PRE at 100M | MID at 50M | MID at 100M |
|---|---:|---:|---:|---:|
| Activation FVU ↓ | 0.4834 | 0.4368 | 0.6298 | 0.5836 |
| Internal FVU ↓ | 0.4042 | 0.3432 | 0.5928 | 0.5293 |
| Median effective dictionary size ↑ | 3,133.6 | 4,952.8 | 5,232.1 | 5,701.0 |
| Maximum top-10% firing share ↓ | 56.33% | 36.88% | 32.46% | 29.32% |
| Maximum top-1% firing share ↓ | 14.29% | 7.27% | 7.91% | 5.80% |
| Full-dictionary Delta relative squared error ↓ | 85.163 | 90.026 | 24.478 | 26.755 |
| Delta-only relative squared error ↓ | 0.851 | 0.937 | 1.517 | 1.215 |
| Delta-only cosine ↑ | 0.394 | 0.305 | 0.631 | 0.669 |

The held-out reconstruction and dictionary-health gate passed in both banks. The gate does not include parameter-Delta error or native-logit agreement. Delta error uses summed squared error divided by summed squared native change on common reference inputs. The zero-change predictor is 1 by definition. Full-dictionary reconstruction error rose in both banks. The Shared partition alone had error 89.743 PRE and 22.868 MID at 100M. The Delta-only reconstruction improved at MID and worsened at PRE. PRE Delta-only remained below the zero-change baseline. Rank-32 SVD achieved relative squared error 0.00154 PRE and 0.00131 MID on the same reference inputs, consistent with the low-rank source updates and without testing component interpretability.

With fixed-support projection replacement, next-token argmax agreement among 8,166 scored rows per owner was 41.72% for the reference and 36.93% for the target at 100M. Corresponding 50M agreement was 41.77% and 37.25%. Mean KL improved from 4.285 to 4.198 nats for the reference and from 5.141 to 5.135 nats for the target. Lower activation and internal FVU support testing a narrow circuit hypothesis. Behavioral interpretation still needs direct native-model interventions, matched random-component controls, and independent validation of the behavioral contrast. This job measured reconstruction and dictionary health. It did not test circuits.
