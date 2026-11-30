# ASPD v3.1 parallel mechanism experiments

## Resource and run record

The 2026-11-29 21:25 EST Slurm check showed no queued jobs for `vinhnguyen1`. Accounting confirmed that the previously tracked B and C jobs had completed. The three research streams began in parallel. Only the lead submits Slurm jobs. Each stream can have one eligible job, and all concurrent allocations together must fit within three GPUs and 24 CPU cores. A and C started at 21:39:38 EST. They accounted for two B200s and eight CPUs at 21:40:55. A preflight caught that some B families exceeded a provisional 512-task-anchor packing cap. The lead held `53442818` before it could allocate resources and submitted `53443496` after offline verification using the existing 1,536 task-anchor budget and untouched 2,048-anchor joint gate pools. The held request allocates no resources.

| Experiment | Research question and present state | Isolated checkout | Job and allocation | Next scientific decision |
|---|---|---|---|---|
| A | Does the larger O/7419 response distinguish contextual role from prompt wording? Three-family pilot verifies exact local motif edges and O-to-motif effects. Role specificity remains open. | `.codex_runtime/temporal-experiment-a-contextual-modulation`, `codex/temporal-experiment-a-contextual-modulation` | `53442829` completed in 4:22. 1 B200, 4 CPUs. | Expand discovery to eight families, freeze controls, and test upstream role-clause content under fixed attention routing. |
| B | Which operation lets a month signal survive a change in format? Eight discovery and 24 holdout families prepared offline. Archived support nominates a late-year class and a format-specific Gate/7417 input. | `.codex_runtime/experiment-b-month-mechanism-ready`, `codex/experiment-b-month-mechanism-ready` | `53443496` started at 21:43:32. 1 B200, 4 CPUs. Peak total three B200s and 12 CPUs. | Test local exact edges and freeze a fresh experiment comparing active September–December donor pairs. |
| C | Is the 4089 gated-MLP interaction specific to numerical identity, an argument role, or a relational frame? Fresh eight-family branch interchange supports framing sensitivity and a more limited Gemma preceding-value dependence. | `.codex_runtime/experiment-c-relational-composition`, `codex/experiment-c-relational-composition` | `53442831` completed in 4:32. 1 B200, 4 CPUs. | Freeze a fresh lexical/role wording discriminator and separate Gemma first-argument tests. |

The checkpoint is the frozen three-model ASPD v3.1 step 61,036. The manifest hash verified on disk is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. Each natural gate measurement uses the joint encoder and the existing BatchTopK contract. Intervention and control arms retain the declared clean binary support. Gate identity includes the PRE or MID bank. Split, backend, and circuit-boundary declarations belong in each experiment's run manifest.

## Historical evidence used for discovery

- A. The source form was held fixed in the prior calendar and warehouse comparison, but the role cue varied with wording. Same-anchor Taylor paths appeared in both roles. The measured total effects of O/7419 give receiver nominations. Gemma L13 O can precede all three sites. SmolLM2 L9 O can precede L10 K/1529, with both L8 MLP components already computed. Granite L20 O precedes the L20 MLP. [Phase 2 report](https://github.com/ntvinh2005/multimodel-ASPD/blob/cc36e5857066f0d9930f5edd87e0f8fe28f51021/docs/multimodel/results/aspd_v3_1_temporal_phase2.md)
- B. Gemma Down/27 supplies part of a late native month message in both formats under the tested clamped path. Restoring L22 V cancels the measured response. Granite qualifies for bidirectional interchange at the final month token after L32. SmolLM2 qualifies into ISO under the prior test and fails a lexical control in the reverse direction. [Experiment B report](https://github.com/ntvinh2005/multimodel-ASPD/blob/44f043f88a4eefff9145e8c7a98efe20a614a8c3/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md)
- C. Historical held-out Up-to-Down effects recur in all three models. Newly measured O-to-MLP effects in Gemma and SmolLM2 have partial Up-restoration support in discovery. The tested first-endpoint messages lack reliable numerical-content transfer. Granite L22 attention occurs after the earlier L18 MLP. The 24 reserved endpoint-binding families remain sealed. [Experiment C report](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md)

## Cross-experiment watch point

A's Gemma L15 Down/MID:7417 and B's Gemma L14 Gate/MID:7417 are distinct physical components reusing the same shared MID gate. The historical archive audit links the latter to A's L15 Down at 48/48 measured A source anchors. These represent 12 distinct prefixes from six independent families, with future suffix variants accounting for the remaining rows. Mean signed Taylor effect was −0.08351 and mean normalized weight was 0.06710. Each of those anchors also has a retained L15 Down→L16 V/PRE:1529 Taylor edge. B independently nominates the same physical L14 Gate for a different receiver, L14 Down/MID:27, in one June example at native source token 11 (signed effect +0.04716, weight 0.04220). The archives have separate anchors and provide no simultaneous witness for both receivers. A's archive lacks targeted measurements of B's L14 Down/27. This supports a testable fork with two candidate receivers in different contexts. Each edge still requires a boundary-specific causal test. [Audit with exact witnesses and input hashes](aspd_v31_parallel_mechanistic_discovery_assets/historical-7417-taylor-v1.json)

```mermaid
flowchart LR
    A14["A · Gemma L14 Gate/MID:7417 · final expression token"]
    A15["A · Gemma L15 Down/MID:7417 · same token"]
    A16["A · Gemma L16 V/PRE:1529 · same token"]
    B14["B · Gemma L14 Gate/MID:7417 · final month token"]
    B27["B · Gemma L14 Down/MID:27 · same token"]
    A14 -->|"Taylor w 0.06710 · 6 families"| A15
    A15 -->|"Taylor w 0.05430 · same anchors"| A16
    B14 -->|"Taylor w 0.04220 · 1 measured witness"| B27
    A14 -.- B14
```

The dotted line marks component identity across distinct archives. It implies no dependency. For example, the A calendar witness uses native token 24 of “The value is 24 August.” Its two-edge path uses anchor `5878beb2e8d8c5c188f6b3c23454cf72e7028c8af4a6f21f94db3657d9024247`. The B June witness uses `f3cb173f00621d4e4cb545248ccdebc2c11716c1777f22458815fb87309367e3`.

B's independent archive readout identifies a restriction on the Gate/7417 hypothesis. At the final source token, MID:7417 had support in 48/48 day-first dates and 48/48 changed-field day-first controls. It had support in 0/48 ISO dates and 0/48 textual product labels. Under the clean support used in those measurements, the nominated L14 Gate/7417 message cannot account for the ISO Down/27 effect. MID:27 fired on 23/48 day-first dates and 26/48 textual product labels, and on 18/48 ISO dates versus 0/48 matched day numbers and 0/48 numeric codes. This is observational evidence of format and lexical/context interaction. It motivates a format-conditional causal test rather than a universal month-role claim.

## Natural gate support across the candidate motifs

A separately frozen natural `test` extraction contains 100,352 aligned anchors from 313 documents. The null expected overlap is the sum across documents of each pair's firing-count product divided by that document's number of anchors. Thus the null retains each gate's overall frequency and per-document prevalence. Lexical trigger position and local token structure remain uncontrolled. These measurements serve as context for the candidate gates. They do not identify the contributing physical component or an edge.

| Gate pair | Firings by gate | Joint anchors | Documents with joint support | Expected joint anchors |
|---|---:|---:|---:|---:|
| MID:1117 with MID:7417 | 183, 61 | 25 | 18 | 0.308 |
| MID:7417 with PRE:1529 | 61, 45 | 28 | 19 | 0.259 |
| MID:7419 with MID:7417 | 555, 61 | 13 | 2 | 4.655 |
| MID:7417 with MID:27 | 61, 215 | 17 | 12 | 0.346 |
| MID:4089 with MID:4783 | 128, 246 | 30 | 20 | 0.940 |

All 13 joint anchors for MID:7419 and MID:7417 come from StackExchange. The four retained MID:7419 windows put the peak on a digit or separator in date-format snippets. The four MID:7417 peaks occur on a month name preceded by a number. Each MID:4089 peak occurs at the last digit of the second year in a range. MID:4783 also has peaks at final digits of standalone years. These examples are chosen high activations in a separate extraction and illustrate potential confounds. [Support audit with archive hashes](aspd_v31_parallel_mechanistic_discovery_assets/natural-support-audit.json)

## First GPU measurements

### A pilot

Job `53442829` completed in 4 minutes 22 seconds. The driver reports 245.20 seconds and 61.96 GB peak allocated GPU memory. One 2,048-anchor joint gate pool contained 66 prompts in three independent families. It produced 2,262 profiles and 156 replay rows. Every same-backend no-op and clamped external write difference was zero, with maximum clean capture disagreement of 3.83e−7 in normalized units. The pilot includes exact local replay of both nominated motif edges in all three models.

Removing O/7419 changed the lawful receivers, including SmolLM2 L10 K. In Gemma L15 Down, the mean magnitude across pilot wordings was 0.00564 for a cross-role patch, 0.00417 for a within-role paraphrase patch and 0.00371 for a norm-matched direction. Down restoration reduced the mean later V patch response from 0.00102 to 0.00033. The norm-matched direction reached 0.00190 at this V receiver. The former result nominates a target for role-selectivity testing and the latter supports part of a bounded pathway with an important specificity control failure. These descriptive means reuse three independent families. They cannot establish role transmission. Full discovery will establish which active learned controls and receivers qualify for an independent test.

### C discovery runtime

Job `53442831` sealed eight fresh families using 640 prompts in eight joint gate pools. The driver reports 257.72 seconds and 62.55 GB peak allocated GPU memory. After checkpoint loading, each family took 2.82–4.91 seconds. The fixed rank-one input vectors of Gate/4089 and Up/4089 are closely aligned after accounting for factor sign (absolute cosines 0.920 Gemma, 0.976 SmolLM2, 0.918 Granite). Median absolute cosines for 256 other matched same-ID Gate/Up pairs are 0.896, 0.954 and 0.912. Their near-parallel reads appear common under same-ID reuse. The writes have separate directions. This geometry suggests a common local read for the two selected branches. The newly measured interchange and matched controls test what this read does.

The price alternative-wording donor keeps both values fixed. Joint Gate and Up interchange closed 0.188, 0.093 and 0.134 of the clean recipient-to-donor Down gap in Gemma, SmolLM2 and Granite. All seven active families per model moved toward the donor above backend disagreement. Family-level intervals for advantages over active learned and norm controls were positive. Weekday and stock-ID references show related discovery patterns. Reference gate support is 8/8 in price, stock ID, year and weekday, compared with 2/8 in city pairs, 1/8 in people pairs and 0/8 in state and color pairs. The same-surface role adjective gives smaller, mixed effects. First-value donor patches support a narrower Gemma hypothesis in temporal and product contexts, with SmolLM2 failing controls and Granite temporal effects moving away from the donor. These results do not identify an endpoint-binding computation. A fresh confirmation will test wording and preceding-value effects separately.

### B balanced Gemma discovery

Job `53443496` completed in 4:25 using one B200 and four CPUs. The 247.45-second driver peaked at 63.09 GiB reserved GPU memory and measured 178 profiles, 113 local cases and 32 native source-path cases across eight independent families. MID:27 fired in 6/6 day-first and 5/6 ISO date examples with the August–December label. It fired in 0/10 January–July dates in each format. The preplanned large month shifts yielded zero active-to-active date donor pairs. The observations localize a group of high-support month labels in the tested prompts. They cannot distinguish labels within that group.

Exact local L14 replays found mean normalized Gate/7417→Down/27 effect +0.12613 across six active written-date families, and Up/27→Down/27 effects +0.33865 and +0.36134 across six written and five ISO families. Norm control mean magnitudes for the same comparisons were 0.01841, 0.01259 and 0.01743. The preplanned learned Gate and Up controls lacked active co-support. Removing L14 Down/27 shifted the late message toward the early-month foil by +0.06054 and +0.08371 in the two date formats, compared with +0.01531 and +0.02966 for strength-matched learned controls. The native trace nominates L15 attention and L19 MLP for restoration. A targeted active-to-active design tests month variation without gate support loss and expands learned-control nominations using discovery coactivation.

## Second-round jobs

| Experiment | Job and status | Scope |
|---|---|---|
| A role discovery | `53444240`, completed 3:16 (driver 188.4 s). 61.97 GB peak allocated. | Reused the pilot's exact pool 512 observation and control data. Encoded only pools 513–514 and replayed all 176 prompts' selected exact arms under globally frozen controls. 416 replay rows across eight families. |
| A fixed-routing attention | `53444746`, completed 4:43 (driver 267.9 s). 56.52 GB peak allocated. | Used saved joint support. 96 receiver cases from eight families. Exact zero clean replay and attention reconstruction error. Gemma and SmolLM2 cross-role phrase effects exceeded the two primary comparison arms in discovery means, with weaker Granite control specificity. |
| B native source preparation | `53444637`, failed after 19 s at its clean native V parity check. | SmolLM2 stopped before any sealed outcome. Granite did not start. The corrected replay keeps equal clean/live/restoration batch shapes while retaining the original tolerance. |
| C independent confirmation | `53444738`, completed 3:53 (driver 224.31 s). 56.71 GiB peak allocated. | Eight fresh families, 224 prompts, pools 528–535. Two of eleven primary tests passed, both in Gemma. Frozen plan SHA-256 `ef680231c02179e257bb4d77c2d9d59c3d4f3ec3493b2723ab03fd5201af9ba2`. |
| B active month donor discovery | `53445259`, completed 3:24 (driver 198.67 s). 60.95 GiB peak reserved. | New September–December donor families isolate coefficient changes on clean active support. Same-surface assigned code roles activated at 16/16 anchors in both formats. The identity donor failed at least one control per format. Local Up-to-Down and written L19 restoration qualified for a narrower test. |
| A independent role holdout | `53445285`, completed 3:40. | Twelve fresh families and 624 readouts. The two local motif links qualified in all models. Downstream semantic role specificity failed, while Gemma Down restoration reduced the terminal response. Prespecified decision file SHA-256 `e3a01f611c48b52211fb42cda20090f5994b3c1ad09f430e364b1600a8cd034d`. |
| B native source retry | `53445891`, completed 1:28. | Same-shaped native restoration at the original tolerance. SmolLM2 L16 MLP mediates a substantial part of the response in both formats, with unresolved semantic specificity. Granite ISO-to-written mode merits a narrower test. |
| B independent local and written-path holdout | `53446377`, completed 4:43 (driver 259.8 s). 63.53 GiB peak reserved. | Twenty-four fresh families. Up-to-Down passed in both formats and Gate-to-Down passed in written dates. Written L19 restoration passed for the late message, with the receiving MLP comparison only partly qualified. Frozen decision manifest SHA-256 `106678f8f227d2578bdf1be39490cf04774c43b8701c8b15549adad2060bad73`. |
| A independent prefix holdout | `53446685`, completed 4:42 (driver 261.54 s). 56.86 GB peak allocated. | Reused sealed support for 144 cases in twelve fresh families. Fixed-routing content changes persisted, while the joint role-selectivity criterion failed. Frozen decision file SHA-256 `e0ac3c8f1fb020891678664ea2f337c76b1fb3191ca6686838e8367606b05a81`. |
| B independent native Granite holdout | `53446942`, completed 0:43 (driver 35.49 s). 12.49 GiB peak reserved. | Twenty-four fresh families and 96 native cases. L32 MLP preparation and the late message qualified for ISO donors into written recipients. The reverse live contrast lost to the code control. Freeze manifest SHA-256 `b4cc26709db45f893c0acd98d0a52614de012598b0e16f3cf7e43fc64830da1c`. |

All jobs request one B200 and four CPUs. The original C 24 confirmation families stay sealed. C's new background pools are disjoint from its targeted discovery pools. B's native source study uses no ASPD gate recapture because it measures native operations from fresh matched prompts.

The final accounting check at 22:15 EST records 20:43 of A B200 wall time, 15:02 of B wall time including the parity stop, and 8:25 of C wall time. It shows 44:10 of aggregate B200 time and a peak concurrency of three B200s and 12 CPUs. All eligible research jobs finished. Only the superseded zero-allocation held request remains in queue. [Accounting export](aspd_v31_parallel_mechanistic_discovery_assets/slurm-accounting.psv)
