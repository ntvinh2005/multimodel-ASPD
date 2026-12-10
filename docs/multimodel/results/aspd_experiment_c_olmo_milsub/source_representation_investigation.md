# Experiment C source representations and dictionary concentration

## Question and prior evidence

The interleaved Experiment C pilot lost MID gate diversity between its logged diagnostics at updates 513 and 705. At the last diagnostic the MID effective dictionary size was 91.6, the top 1% of features accounted for 90.99% of firings, and the training health monitor paused. The older Gemma–SmolLM2 investigation identified endogenous sparse competition, local and shared encoder drift, and readout drift in its non-z-scored collapse. Its matched z-score arm recovered diversity through step 1,221. The present test asks whether native activation diversity or similarity helps explain Experiment C under z-scoring. [Experiment C pilot](https://github.com/ntvinh2005/multimodel-ASPD/blob/d5b329332d63050f7f8c87f28d3d5dbc5666867e/docs/multimodel/results/aspd_experiment_c_olmo_milsub/source_order_pilot.md) · [Historical root-cause investigation](../../aspd_v3_gate_collapse_root_cause_report.md)

## Cohort and capture

The assay uses 16 validation pools of 2,048 common anchors, alternating general and related data. Cohort order is a seeded content-hash order within each domain. The exact four-tokenizer intersection requires matching character boundaries, UTF-8 boundaries and decoded canonical prefixes. Each document contributes to one pool. The final document in a pool may contribute a shortened anchor prefix. The first two pools serve as the numerical canary and remain in the descriptive cohort. Both training configurations use the same validation/test bucket specification. The compiled input receipt supplies the document split, domain and deduplication evidence. The sealed open-ended study used the test split. The assay also excludes its documented confirmation routing buckets without reading sealed content.

| Model | Native depth | Selected layers, zero-based | PRE pre-hook input | MID pre-hook input |
|---|---:|---|---|---|
| Gemma 2 2B IT | 26 | 9–16 | `input_layernorm` | `pre_feedforward_layernorm` |
| SmolLM2 1.7B Instruct | 24 | 8–15 | `input_layernorm` | `post_attention_layernorm` |
| OLMo Reference | 16 | 7–14 | `self_attn.q_proj` | `mlp.gate_proj` |
| OLMo MilSub | 16 | 7–14 | `self_attn.q_proj` | `mlp.gate_proj` |

All four models run in frozen BF16. The Gemma and SmolLM2 tensors are residual inputs to the indicated RMS norm modules. OLMo uses post-sublayer normalization and the registered projection inputs. The sites differ in residual and normalization geometry across families. The selected windows also occupy different relative depths. Applying per-anchor L2 normalization controls row magnitude in the target analysis and leaves these boundary and depth differences in place. Source commits, serialized native tokenizer digests, attention implementations and resolved hook paths are in the [measurement export](source_representation_assets/workbench.json).

## Metrics and uncertainty

Centered covariance eigenvalues are computed in the smaller of feature and anchor space using FP32 without TF32. Stable rank is the covariance trace divided by its largest eigenvalue. Effective rank exponentiates the entropy of trace-normalized eigenvalues. Available dimensionality is `min(A − 1, d)` for the unresampled matrix. The norm quantiles are calculated before centering. The common-mean fraction is squared mean norm divided by average squared row norm. Cross-document cosine excludes pairs from the same document. Coordinates with largest centered variance are reported with their marginal variance, mean and maximum absolute activation. The L2 concatenation joins eight individually normalized layer targets. [Per-layer table](source_representation_assets/diversity.csv) · [Full spectra and statistics](source_representation_assets/native-spectra-and-metrics.json.gz)

Linear CKA uses separately centered representations, identical anchor rows, and their cross-product's squared Frobenius norm. Full-cohort matrices use every anchor in a domain. The null permutes whole document blocks within each pool and preserves the order of two sampled positions in each document. The matched subsample uses the same positions. Document-bootstrap intervals use that same bounded subset, resampling whole documents with replacement within pool for 64 draws. Effective-rank intervals therefore describe the smaller document-balanced estimand. Firings are also bootstrapped by document, conditional on the gate support already selected within each pool. These intervals describe the sampled documents at fixed checkpoints. [Kornblith et al., 2019](https://proceedings.mlr.press/v97/kornblith19a.html) · [CKA matrices and uncertainty](source_representation_assets/cka.json)

Checkpoint replay preserves the historical learned tensors, pool size, z-score, natural support, continuous activation codes, and checkpoint dead-feature state. It records local token outputs, cross-model token outputs, the mean-pooled representation fed to the feature readout, the projection logits and normalized logits. Activation FVU is the original full-dictionary objective evaluated layer by layer. AuxK eligibility and positive selections are measured with the checkpoint dead mask. Gradients were not evaluated. OLMo step 500 was unavailable locally after verified checkpoint rotation. The step-705 weights and archived Gemma–SmolLM2 step-1,221 weights were used for matched held-out replay. The earlier training traces are reported separately.

## Results

The assay completed with **32,768 distinct common anchors in 103 documents**, with 16,384 anchors in 54 general and 49 related documents. The related set contains 43 Wikimedia and six Pile Wikipedia documents. The general set includes nine source groups and is dominated by Pile-CC and StackExchange by document count.

### H1 · Native activation diversity

On all common anchors, each OLMo model had a higher mean layer effective rank than Gemma or SmolLM2 in every domain, site and normalization cell. The table averages the eight selected layers within each model and weights the two models in each pair equally.

| Domain | Site | Raw effective rank A | Raw effective rank B | L2 effective rank A | L2 effective rank B | L2 rank / available dimensions A → B |
|---|---|---:|---:|---:|---:|---:|
| General | PRE | 278.2 | 804.3 | 647.3 | 849.2 | 29.9% → 41.5% |
| General | MID | 288.7 | 808.7 | 657.2 | 847.9 | 30.3% → 41.4% |
| Related | PRE | 232.0 | 718.5 | 538.7 | 750.2 | 24.9% → 36.6% |
| Related | MID | 244.0 | 726.9 | 554.4 | 756.8 | 25.6% → 37.0% |

Stable rank is higher in the OLMo pair in all four cells, and each OLMo model also has higher effective rank on the eight-layer concatenation in both activation spaces. SmolLM2's raw covariance is highly anisotropic, at about 1.2 effective directions, and row-wise L2 normalization raises its layer-average rank to 551–661. At SmolLM2 layer 11, 34 native position-zero anchors out of 16,384 in each domain account for 97.3–97.7% of the raw squared norm, depending on site and domain. A small number of first-token activations therefore have disproportionate influence on the raw Pair A comparison.

The preregistered endpoint document subsample retained the raw-rank direction. In the L2 representation, its normalized-rank contrast B minus A reversed. MID intervals were [−4.34, −2.10] percentage points for general and [−3.70, −1.21] for related. A post-hoc sensitivity check kept the same documents, pool strata, row count and bootstrap draws, and moved the two positions to the first and third interior quartiles. The L2 MID intervals became [+2.22, +4.59] and [+0.97, +4.73] percentage points. The raw direction stayed positive. The exact full-cohort point estimates and both bootstrap position rules are reported because they answer different questions about anchor placement. Overall H1 is **weakened**, with no consistent evidence of an OLMo-specific MID diversity deficit under the registered capture rules. [Anchor-position sensitivity](source_representation_assets/anchor-position-sensitivity.json) · [Raw spectra](source_representation_assets/singular-spectra-raw.png) · [L2 target spectra](source_representation_assets/singular-spectra-l2.png)

### H2 · Between-model similarity

| Domain | Site | CKA at corresponding layer positions A → B | Concatenated CKA A → B | B matched / shuffled on endpoint subset |
|---|---|---:|---:|---:|
| General | PRE | 0.245 → 0.979 | 0.273 → 0.985 | 0.939 / 0.439 |
| General | MID | 0.231 → 0.980 | 0.255 → 0.986 | 0.939 / 0.441 |
| Related | PRE | 0.265 → 0.991 | 0.294 → 0.993 | 1.000 / 0.373 |
| Related | MID | 0.252 → 0.990 | 0.278 → 0.992 | 1.000 / 0.378 |

The mean-diagonal endpoint bootstrap contrast B minus A was positive in every domain and site. Its MID intervals were [0.168, 0.499] and [0.152, 0.331]. On the interior subset the MID matched/shuffled estimates were 0.995/0.718 for general and 0.995/0.638 for related in OLMo. In Gemma–SmolLM2 the corresponding estimates were 0.875/0.595 and 0.891/0.556. The change in Pair A's CKA across full-cohort and smaller samples underscores sensitivity to anchor geometry. The OLMo pair is consistently more similar. This part of H2 is **supported**. Whether that similarity contributes to concentration is **unresolved**, particularly because the same high similarity occurs at PRE. [Cross-model heatmaps](source_representation_assets/cross-model-cka.png) · [General within-model heatmaps](source_representation_assets/within-model-cka-general.png) · [Related within-model heatmaps](source_representation_assets/within-model-cka-related.png)

### Learned representation and final gate support

| Domain | Site | A step 1,221 effective dictionary | B step 705 effective dictionary | Top 1% share A → B | Activation FVU A → B |
|---|---|---:|---:|---:|---:|
| General | PRE | 2,641.9 | 953.4 | 15.9% → 34.7% | 0.562 → 0.822 |
| General | MID | 2,259.1 | 87.5 | 19.4% → 90.8% | 0.589 → 1.201 |
| Related | PRE | 1,978.3 | 793.7 | 20.5% → 37.8% | 0.587 → 0.839 |
| Related | MID | 1,653.1 | 86.1 | 23.9% → 91.2% | 0.617 → 1.236 |

The MID effective dictionary intervals conditional on observed support were [86.0, 88.7] general and [85.0, 87.0] related at step 705. Both checkpoints retained exactly 32 selections per anchor on average. On general MID, OLMo's local effective ranks were 425.5 and 410.7, its flattened shared rank 387.7, mean-pooled readout-input rank 36.0, raw logit rank 10.6 and normalized logit rank 81.5. Its corresponding PRE readout-input, raw logit and normalized logit ranks were 31.6, 25.5 and 41.3. The raw readout is the first of those stages where the OLMo MID rank drops below the corresponding PRE rank. Normalization raises the MID rank above PRE while MID's final support remains much more concentrated. The healthy historical arm had a lower mean-pooled MID rank of 2.1 and higher normalized logit rank of 164.5. Thus neither the native rank nor the mean-pooled rank alone orders checkpoints by gate utilization.

The general MID median normalized mean logit among the 82 most frequently selected OLMo features was 0.610, versus 0.298 in the tied bottom-quartile group. The corresponding historical values were 0.158 and −0.044. Raw and normalized across-anchor feature moments and coverage are retained with the selection counts. The recurrence of concentration alongside high positive-candidate counts and broad native variability favors a learned readout and sparse selection explanation over low source diversity. Frozen endpoint replay cannot identify when the learned stages changed or separate optimization from a source-pair/optimization interaction. The step-500 weights are unavailable, so a within-run decrease in local, shared or logit rank is **unresolved**. [Checkpoint stage spectra](source_representation_assets/checkpoint-stage-spectra.json.gz) · [Per-feature logit and selection statistics](source_representation_assets/gate-feature-moments.csv.gz)

### Boundaries on interpretation

The MID gate concentration recurs in general and related held-out pools. Its resemblance to the step-705 training statistic is a cross-split comparison. Neither result isolates the effect of the training-domain mixture. The original hook definitions, differences in depth and residual normalization, and family-specific native context windows remain plausible explanations for portions of the native contrast. Pair A and Pair B also differ in the O projection bank, training step and historical training runtime. These frozen endpoint results establish observed representation and selection differences under the registered protocols.

## Reproduction and execution receipt

One inference-only B200 job `54954016` completed in 4m55s with exit `0:0`, 8 allocated CPUs and a 96 GiB RAM request. Peak reported host RSS was 20.4 GiB. Capture and checkpoint replay took 112.5 s and covariance analysis took 145.8 s. The two-pool canary compared 40 statistics with FP64 on 128 anchors per pool. The maximum CKA absolute error was 6.83e-7 and maximum relative effective-rank error was 4.15e-6. The 16-pool cache and full measurements occupy about 19 GiB. The archived Pair A replay staged 3.70 GB of verified inference tensors. [Pinned inference implementation](https://github.com/ntvinh2005/multimodel-ASPD/commit/be887d453d3cea66113f18cb4d08eb1e7d07adb4) · [Pinned historical model-only archive](https://huggingface.co/VinhNguyen21112005/multimodel-ASPD/tree/a3c39428356e6a4e0e39ab6e3899e8716ff05abc/historical/gemma-smol-gate-collapse-recovery/per-anchor-zscore/step-000001221) · [Precision checks](source_representation_assets/precision.json)

The output root is `work/out/multimodel/aspd_v3/experiment-c-olmo/source-representations/job_54954016`. It holds `provenance.json`, the 16 checksummed pool receipts and caches, and `analysis/measurements.json`. The frozen protocol digest is `6c4ec0b20ed202e00062ca0da646d46604584b08de61959ce8234c6733f913c8`. The launcher calls the capture and analysis modules in sequence. The publication module renders the summary, CSV and plots from the verified output root. The anchor-position check uses the saved cache without model forward passes.

Six CPU regression tests passed in `tests/test_experiment_c_source_representations.py`. The Workbench passed all 85 tests and its production build. Browser interaction was not rerun. [Published asset checksums](source_representation_assets/SHA256SUMS)

## Matched short training design for a separate approval

Use Gemma–SmolLM2 as the previously successful control and OLMo Reference–MilSub as the comparison. Compile a training cohort on the exact same four-model canonical anchors with one shared document order, the Experiment C 90/10 mixture, identical 2,048-anchor pools and common held-out pools. Match runtime, AuxK implementation, target preparation, dictionary size, TopK, encoder depth, optimizer, diagnostic cadence, exposure budget and seeds. Freeze a common bank assignment and homologous capture rule before running either arm. A q-projection input and MLP gate-projection input capture could be checked for all four sources as a prospective common rule, with the original hook assay retained as historical context.

Run at least three paired seeds through the existing early health checkpoints, stopping arms at the same preregistered health threshold. Use the trajectories of shared readout-input rank, normalized logit rank, firing entropy and activation FVU together. Compare both architectures on identical data, with exact anchor counts and intervention code sealed before seeing outcomes. Pair A under the Experiment C runtime is the essential control for separating model composition from runtime and data policy. A successfully matched experiment could support a composition effect. Identifying similarity itself as a cause would additionally require source pairs that vary in similarity while keeping within-model diversity and capture boundaries comparable.
