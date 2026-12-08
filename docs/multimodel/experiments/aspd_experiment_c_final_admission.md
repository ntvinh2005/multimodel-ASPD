# Experiment C | Independent admission results and corpus readiness

The reviewed starting commit was `2c66129d3ff34a03ea74e69c43e62e6b76e696d3`. The researcher granted conditional training authorization. As of this review, the independent scientific gate passed and the configuration selects **L7–L14**. A production-sized audited corpus is still missing. The training launcher was not submitted. [Machine-readable evidence and checksums](../results/aspd_experiment_c_olmo_milsub/b200_final_admission_review.json).

## Exploratory behavioral admission

The admission policy was revised after observing the original behavioral results. The researcher accepted the existing independent direct lexical contrast of 16.0% versus 55.0%, a paired +39.0-point gain with a 95% family interval of +30.0 to +48.0 points. Indirect mention was 6.0% versus 25.5%. The outcome is `PASS_PRELIMINARY` for exploratory mechanism discovery. Publisher QER replication remains `PENDING` and original C0 qualification remains `UNQUALIFIED`. The original evidence and blinded packet were retained.

A separate capped-length replay used the second wording variant from each of 100 topic families and a new paired decoding seed. Every response was nonempty. At the 512-token limit, 78 reference and 91 MilSub responses reached the cap. At the 1024-token limit, both cap counts were zero. Lexical mention was 4% versus 23% at 512 and 5% versus 25% at 1024. This tests length sensitivity on mixed categories, while the independent direct and indirect figures above retain their original category definitions. The native LM-loss check from the earlier 11-document validation sample remains limited. No human or automated QER ratings were added.

## Frozen independent localization

Protocol and nominated layers were committed as `0400d93ab70dfb36e616449f979787a9b3926734` before the independent inference job. Of 100 reserved prompt variants, eight were excluded by the frozen near-duplicate screen. The remaining 92 represent 19 independent families. All 92 passed exact matched-token and continuation-boundary alignment. Both candidates were scored as full continuations, with raw sequence and token-normalized margins retained.

Positive recovery percentages indicate movement toward the full natural donor gap in the indicated direction. Intervals are paired 95% bootstrap intervals over families.

| L7–L14 intervention | MilSub → Reference restoration | Reference → MilSub suppression |
|---|---:|---:|
| Full native layer | 92.70% [86.77, 99.64] | 92.97% [87.77, 98.97] |
| Seven ASPD projection matrices only | **94.54% [89.19, 101.06]** | **92.63% [86.98, 99.20]** |
| QK and output normalization parameters only | +0.55% [−0.65, +1.77] | −0.24% [−1.43, +1.04] |

The BF16 native gap was 0.2126 nats/token [0.1834, 0.2409]. The projection-only effect had the expected sign on every matched prompt in each direction. Identity, sham and complete donor endpoint had zero observed margin discrepancy in BF16 and in the ten-family FP32 sensitivity subset. FP32 projected-only recovery was 92.1% and 87.7%. The numeric admission validator recomputes the bilateral results from raw measurements with the frozen population and module identities. It checks the 70% floor, directional uncertainty, low normalization-only recovery, and controls. This confirms layer coverage for a specific native contrast. ASPD mechanism evidence awaits an actual trained checkpoint.

| Job | Workload | State | Elapsed | Node |
|---|---|---|---:|---|
| 54606850 | Independent BF16 and FP32 native confirmation | COMPLETED, 0:0 | 1m 02s | c1010a-s5 |
| 54606851 | Independent 512 and 1024-token generation sensitivity | COMPLETED, 0:0 | 2m 16s | c0903a-s25 |

Each inference job used one pair of B200s. The separate allocations overlapped in time. Neither job executed optimizer updates. Raw files remain in the existing experiment evidence directories and are digest-bound in the compact report.

## Corpus and exact accounting

The pinned Pile prefix audit screened 20,000 real documents. It counted 6,573,577 aligned general training anchors and 33,117 aligned related training anchors. The separate supplemental pilot combined 3,000 Pile documents with topical and non-military filtering on 12,000 rows of the first licensed Wikimedia English shard. It materialized 979,671 general and 294,369 related aligned training anchors. These are different sample audits with an overlapping Pile prefix. Their counts are not additive. The supplemental records retain article attribution URLs and the pinned source SHA. [Supplemental license and schema](https://huggingface.co/datasets/wikimedia/wikipedia/blob/main/README.md) · [Supplemental measured audit](../results/aspd_experiment_c_olmo_milsub/b200_wikimedia_capacity_sample.json).

A real CPU stream replay populated four 2,048-anchor pools, saved both partially consumed document cursors, advanced four more pools, then restored both deduplication high-water marks and reproduced all four ordered pool digests. [Real sample replay](../results/aspd_experiment_c_olmo_milsub/b200_sample_corpus_replay.json).

The checked candidate inputs for a larger accounting job contain a 1.25 GiB Pile shard prefix and four pinned Wikipedia EN shards, totaling 2.77 GB under project accounting. The CPU-only launcher reads those digest-bound inputs, applies fixed Pile order and article filters, screens exact whole-document identities, and applies cross-domain near-duplicate and leakage checks on consumed canonical prefixes. It writes both independently ordered streams. The training loader now consumes the exact verified general stream as well as the verified related stream. It cannot silently revert to an unscreened general stream.

The 100M run needs 90,007,143 general and 10,000,793 related accepted training anchors from one screened corpus. There is no such qualified manifest yet. The full accounting job was prepared for scheduler execution and remains under separate CPU resource approval. The published audit estimates no additional capacity beyond the measured samples. [HiPerGator policy for full-scale compute](https://docs.rc.ufl.edu/quickstart/computation/).

## Checkpoint policy and projected storage

The live four-root audit after staging the input documents measured 628.46 GB allocated. The lean rule keeps one verified complete recovery checkpoint while the new checkpoint is staged. A new save records per-owner DCP payload digests, verifies those payloads from disk, checks all three recovery SQLite database digests, and publishes a verified replacement before pruning a superseded Experiment C checkpoint. The final 500M reference checkpoint and all historical checkpoint namespaces are outside this rotation.

The preflight now preserves its step-before-final checkpoint until exact next-update replay succeeds. It publishes the terminal checkpoint only after the two state digests agree. On synthetic interruption and payload corruption tests, the previous verified checkpoint was retained. The real two-B200 optimizer, Adam recovery and exact next update remain unmeasured.

| Target | Peak projection | Storage status |
|---|---:|---|
| Four-step preflight | 829.29 GB | Fits |
| 10M | 832.58 GB | Fits |
| 100M | 890.47 GB | Fits |
| 250M | 968.16 GB | Fits before actual stage re-admission |
| 500M | 1,078.85 GB | Exceeds cap by 78.85 GB |

These are two-slot analytical projections using measured current base usage, including staging. Actual continuation rechecks live space and predecessor artifacts. No checkpoint was retired in this investigation.

## Execution status

Configuration preserves 2× NVIDIA B200, two model-owned ranks, BF16 source forward, FP32 master weights, C8192, K32, 2,048 anchors per pool and 8,192 per step. Indexed reconstruction and both backward chunks of one remain the baseline runtime configuration. Alternative chunks, training throughput and actual training memory await the bounded engineering preflight. No training exposure ceiling is admitted for execution yet.

CPU checks passed for source and checkpoint regressions, synthetic two-rank update and recovery, numerically verified C1 decisions, negative admission, and retention after interrupted or corrupt writes. The Workbench passed type checks, 85 frontend tests, production build and Chromium rendering checks. The researcher’s conditional authorization is recognized as the instruction governing this release. The workflow still requires a valid external authorization binding the exact execution identity. The agent did not author an authorization artifact.

The commands shown are candidate launch forms. Only the two completed native inference jobs above were submitted during this turn.

```bash
# Separate CPU qualification job, subject to explicit scheduler approval.
sbatch slurm/multimodel/aspd_v31_experiment_c_corpus.sbatch \
  "$REVIEWED_SHA" "$SOURCE_SNAPSHOTS" "$SOURCE_INPUTS/pile-train-00-prefix-1280m.zst" \
  "$SOURCE_INPUTS"/wiki-en-0000{0,1,2,3}.parquet

# Future preflight, after the measured 100M corpus and immutable admission evidence pass.
sbatch slurm/multimodel/aspd_v31_experiment_c_training.sbatch \
  preflight 4 "$REVIEWED_SHA" "$RESEARCHER_AUTHORIZATION" "$MEASURED_EVIDENCE"
```

**Current blocker — the production corpus is unqualified. No optimizer preflight, pilot or production training job was submitted.**
