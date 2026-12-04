# Open-ended Universal Mechanism Discovery · Phase 0–3A

This experiment builds a catalog of candidate computational patterns using natural, unlabeled text. A catalog entry records which documents and physical ASPD components contributed to a discovered pattern, which views recover it, and where the pattern fails. The study stops at automatic behavior discovery. Circuit mining, pathway completion, and causal confirmation of pattern semantics are future stages.

## Data and checkpoint

The frozen step-61,036 Multimodel ASPD v3.1 manifest is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. Its physical coverage is 56 logical matrices each for Gemma, SmolLM2, and Granite, with 168 matrices total. All 8,192 gate IDs per PRE and MID bank remain eligible. Native model and tokenizer revisions come from the frozen contract. Joint BatchTopK keeps the original 2,048-anchor pool and 32 selections per anchor on average in each bank. Gate statistics are frozen.

The dataset uses the pinned Pile Uncopyrighted revision `3be90335b66f24456a5d6659d9c8d208c0357119`. Rows come from the upstream HF stream called `train` and the original ASPD document-hash `test` buckets. The original ASPD training stream read the hash `train` bucket instead. This distinction matters for interpreting split names. Unseen status applies to ASPD fitting. Exposure during pretraining of the three language models is unknown. The archived background pool uses the disjoint ASPD `validation` buckets, with separate deterministic lanes for canary, discovery and development. Each raw shard logs the exact companion file and SHA-256. A lane cycles through its pinned pool files when more chunks are required. Support may therefore depend on the companion text.

One window was selected per document using a fixed hash seed, before any predictions or component measurements. The nominal geometry is 36 words of context and 8 of continuation, with the boundary adjusted to an exact shared native token boundary. Every retained input boundary is exact across the three tokenizers. Tokenization disagreements and missing native positions are exposed in the browser. Only context tokens enter BatchTopK. Teacher-forced continuation tokens are used to score the target during the model forward. No behavioral labels, circuit templates, attention heads, or component IDs are used as filters.

| Cohort | Documents | Purpose |
|---|---:|---|
| Canary | 256 | Numerical and computational characterization |
| Discovery | 7,000 | Feature selection, representation and pattern fitting |
| Development | 1,500 | Rank and restart selection, agreement and diagnostic evaluation |
| Confirmation | 1,500 | Sealed prospective cohort |

The 10,000-document research manifest is `9af88de02ca6567cb25b6eefcc6819500e8465dbd7412c61a7cdddf052d3cacb`. Collection visited 1,220,738 source rows. The 7,000 discovery samples cover 17 original Pile sources, with 2,258 Pile-CC, 1,223 StackExchange, 1,208 PubMed Abstracts, and 617 Wikipedia samples. The preparation rejected 954 rows for alignment or context/continuation geometry, 31 exact duplicate windows, and nine LSH-screened near duplicates. This is a diverse convenience sample from the front of the pinned stream. Source prevalence and near-duplicate checks are descriptive of this sampling procedure. The independent canary manifest is `53d28eaa942e2ed62b53fe6ee3a2ceb5557417b06205275dc0636a23eb8920c4`.

## Measurement and canary

For every active feature at every exact context anchor, the runner reads the physical projection input, computes the signed coefficient `e = v·x`, normalized contribution `|e| ||u||/σ` and signed attribution `∇ᵧ score · (e u)`. An inactive coefficient is structurally zero under the observed shared binary gate, and the sparse cache encodes its status explicitly. Native tokens with no exact joint anchor have missing measurements. Every logical matrix has separate identity and bias is retained in the native model. The relative output error compares the sum of rank-one writes to the native matrix output, including any native bias. This is a diagnostic for physical reconstruction, with a separate centered output FVU. It differs from residual activation FVU and from circuit coverage.

The scalar objective is the sum of target native token log probabilities divided by the number of UTF-8 bytes in the common continuation. The geometric mean target-token probability is a separate confidence diagnostic. Comparison of confidence across models depends on native tokenization. A full ablation deletes one physical write at one token while leaving native weights, biases and all other gate choices intact. Clean, deletion and central finite-difference lanes have identical native geometry. The local linear prediction of a deletion is the negative of gradient-times-write. The canary tests 32 diagnostics per model spread across the covered matrix types and coefficient-attribution magnitudes.

The frozen rule requires at least 75% of tested effects above 10× the independent same-geometry floor, at least 80% sign agreement, Spearman at least 0.70, and at least 55% alignment coverage per model. The same thresholds were used for both arithmetic variants.

| Model | Context positions with exact anchors | Native BF16 sign and Spearman | Widened FP32 sign and Spearman | Widened resolved |
|---|---:|---:|---:|---:|
| Gemma | 13,940 / 14,794 | 46.9% / −0.176 | 100% / 0.9960 | 32 / 32 |
| SmolLM2 | 13,940 / 15,449 | 46.9% / −0.195 | 100% / 0.9993 | 32 / 32 |
| Granite | 13,940 / 16,586 | 40.6% / −0.248 | 100% / 0.9972 | 31 / 32 |

The native BF16 ablation assay failed even though repeated clean runs were exact. Its finite differences were also poorly predicted. The repair reused the exact sealed BF16 BatchTopK support for every canary anchor and widened the existing frozen BF16 weights to FP32 for the physical reads and native forward/backward computations, with TF32 disabled. Widening sharply improved agreement in the matched assay. It exposes a precision limitation of the original measurement at the tested effect sizes. Ablation agreement is established for the widened assay and the original BF16 result remains a failure. Median absolute shifts of the untouched objective between native and widened runs were 0.00192, 0.00158, and 0.00185 nats per UTF-8 byte in Gemma, SmolLM2, and Granite. The maxima were 0.00859, 0.01784, and 0.01785.

The BF16 and widened canaries were Slurm jobs 54004035 and 54005636. Each used one B200 and four CPU cores. The BF16 runner took 291.7 s and wrote 564.0 MB of raw measurement data. The widened runner took 335.0 s, reserved 72.97 GB of GPU memory at peak, and wrote 564.1 MB. The completed widened profile seal is `c314e4fa1caff67e0d2779d71d203cd3ed5b519d4311d55a9afd8dc4c39e6d26`. Measured resolution is scoped to this diagnostic selection and the widened computation. Large ablations in a new pattern still require independent checks.

## Full-cohort profiling

The discovery and development profiles finished on 8,500 independent windows. They contained **462,627 exact shared context anchors**. The native-token denominators were 493,796 for Gemma, 512,165 for SmolLM2, and 550,950 for Granite. Coverage was 93.7%, 90.3%, and 84.0%, respectively. Each retained anchor was profiled in every covered matrix under its bank's frozen support. The raw cache contains **2,452,700,976 active physical component instances**. Coefficients and signed attribution are cached directly. The companion normalization table recovers normalized contributions without repeating inference. Unaligned native positions stay outside the represented population.

| Slurm job | Split | Documents | Shared anchors | GPU allocation time | Measurement bytes |
|---|---|---:|---:|---:|---:|
| 54008698 | Discovery part 0 | 3,516 | 190,473 | 17 min 26 s | 7,751,109,855 |
| 54008699 | Discovery part 1 | 3,484 | 189,481 | 16 min 02 s | 7,708,832,608 |
| 54008700 | Development | 1,500 | 82,673 | 9 min 21 s | 3,368,641,610 |

The three jobs each had one B200 and four CPU cores. Aggregate full-cohort profiling was 42 min 49 s of B200 allocation. The two canaries added 11 min 01 s, for 53 min 50 s total. Peak B200 reservation in the complete cohort was 73.35 GB. Raw full-cohort measurements total 18,828,584,073 bytes, as counted before the terminal summary and seal. Median per-matrix relative output MSE was 0.212 in Gemma, 0.347 in SmolLM2, and 0.334 in Granite. Profiling kept the 1,500 confirmation documents unopened. No confirmation profile or fit was created.

## E0–E6 methodology

| Method | Input and fitting |
|---|---|
| E0 | TF-IDF context embeddings reduced by discovery-fit truncated SVD, then spherical K-means |
| E1 | Shared PRE/MID gate activations aggregated across the exact context anchors, then spherical K-means |
| E2 | Separate spherical K-means for each model's physical normalized contributions |
| E3 | Separate spherical K-means for each model's signed summed prediction attributions |
| E4 | Multi-view spherical K-means over individually unit-normalized attribution views, with separate view memberships and refits |
| E5 | Per-model sparse NMF over separate positive and negative attribution channels |
| E6 | Sparse shared-private multi-view NMF with factors scoped to three models, each pair, or one model. Each included view learns its own characteristic physical factors |

The raw cache includes all modeled matrices. To keep clustering tractable, each physical view retains the top 4,096 columns by discovery-only energy. Each run logs its retained energy. Summing signed attributions may cancel opposing effects at different tokens. The Workbench retains token-level signs for listed characteristic components and the raw measurements can support other aggregations. Matrix columns in the clustering model refer to exact physical factors, with no correlation matching of unlike factor signs assumed.

The search uses ranks 8, 16 and 24 with three seeded restarts. Discovery supplies fit matrices, centroids, dictionaries, projections, NMF membership thresholds and matching permutations. Development chooses a rank and restart based on occupancy, repeatability and method-specific fit quality. Development scores are exploratory selection diagnostics. Each model's refit uses its own view alone and learns a matching permutation to the joint fit on discovery. Jaccard agreement is then measured on development. Joint fitting and apparent agreement can be induced by the objective, so independent recovery and cross-view disagreement are reported alongside fitted group membership. NMF membership uses a discovery-fit 90th-percentile threshold over positive loadings. Contexts can meet several thresholds or none.

Lexical comparisons include mean within-pattern TF-IDF cosine and maximum overlap with the E0 partitions. The latter has a shuffled assignment reference. Confidence differences are observational and potentially confounded by text source, tokenization, context length and model ability. Examples labeled negative are low-membership contrast contexts rather than negative labels for a mechanism. Context diversity is reported by source composition and by lexically distant examples. No pattern receives an automatic interpretation.

## Discovery and development results

The 13 fits below compare all seven methods on the same 7,000 discovery and 1,500 development documents. The median stability is the pattern-wise development Jaccard across seeded restarts, after a discovery-only permutation match. Overlap counts documents with multiple memberships. E0–E4 use hard assignments by design.

| Method and view | Patterns | Median stability | Development overlap | Development unassigned |
|---|---:|---:|---:|---:|
| E0/text | 8 | 0.546 | 0 | 1 |
| E1/shared | 8 | 0.652 | 0 | 0 |
| E2/gemma | 8 | 0.824 | 0 | 0 |
| E2/granite | 8 | 0.578 | 0 | 0 |
| E2/smol | 8 | 0.859 | 0 | 0 |
| E3/gemma | 8 | 0.452 | 0 | 0 |
| E3/granite | 8 | 0.533 | 0 | 0 |
| E3/smol | 8 | 0.521 | 0 | 0 |
| E4/joint | 8 | 0.301 | 0 | 0 |
| E5/gemma | 24 | 0.456 | 1,027 | 120 |
| E5/granite | 16 | 0.672 | 437 | 296 |
| E5/smol | 16 | 0.718 | 385 | 322 |
| E6/joint | 24 | 0.525 | 927 | 106 |

E5 found substantial overlap in independently fitted attribution views. Gemma had 1,027 overlapping development documents, SmolLM2 385, and Granite 437. E6 yielded 24 patterns with 4 fitted in all three views, 11 in paired views, and 9 in one view. Of the 1,500 documents, 927 reached more than one E6 membership threshold and 106 reached none. The median E6 pattern contained 119 development documents. Its median maximum text-cluster Jaccard was 0.078, compared with 0.072 for the shuffled reference. This baseline addresses text partition overlap. It leaves residual lexical and source confounds open.

Independently refitted single-model clusters recovered E4 memberships weakly. Median development Jaccard was 0.090 in Gemma, 0.225 in SmolLM2, and 0.181 in Granite. For the four E6 factors fitted in all three views, the median independently recovered membership overlap was 0.050, 0.284, and 0.474 respectively. The low Gemma recovery limits a three-model interpretation of these group fits even when repeated joint fits are stable.

E1 exceeded the shuffled lexical overlap by 0.098. E2 exceeded it by 0.078–0.105 across the three views. E3, E4 and E6 were within 0.007 of the shuffled reference on the median pattern-wise excess. These are comparisons against the chosen lexical representation and a shuffled reference. E2 pattern members had a median confidence advantage of +2.8 to +3.5 percentage points, while the E6 median member-minus-other contrast was −0.8 points. These differences are exploratory associations.

The 4,096-column budget retained 37.9% of the discovery attribution energy in Gemma, 63.1% in SmolLM2 and 61.3% in Granite. This model-dependent retention is one plausible contributor to the independent recovery asymmetry. E2 retained 71.7%, 56.8%, and 64.9% respectively. The raw profiles preserve the omitted values for a later comparison using the same documents and alternative feature budgets.

### Patterns and counterexamples to review

- **E6/joint/22** is the most stable three-view factor by the measured restart diagnostic. It covered 151 development documents with Jaccard stability 0.756. Independent recovery was 0.067 in Gemma, 0.489 in SmolLM2, and 0.505 in Granite. Its stronger examples include a troubleshooting passage from Pile-CC and a professional ethics abstract. Low-membership examples include cookie-handling and API-client snippets. Open the disagreement examples to compare how each eligible model views the same document.
- **E6/joint/03** is a Gemma–Granite fitted factor with 131 development members and stability 0.671. The separately fitted models have Jaccard 0.062 and 0.728 with the joint membership. Its within-fit pairwise view overlap is 0.071. Reference examples include a database query thread and an older workstation support question. Low-membership examples include a biomedical assay and a particle-physics passage. The large recovery asymmetry makes this factor a useful counterexample to interpreting paired fit scope as a shared computation.
- **E6/joint/12** is scoped to Gemma. It covered 128 development documents with stability 0.812 and independent Gemma recovery 0.596. Strong examples include a legislative passage and a dose experiment. The first two loading entries both use physical factors at L10, K and V, with ID 6274 and negative-attribution channels.

The fitted scope of a factor is its model mask. Workbench disagreement examples require different threshold votes among eligible views. Only measured votes in the eligible scope count. The review release derives these example IDs from the saved scores and memberships after fitting. Coefficients, memberships, basis weights, and all run metrics retain the original fit.

The initial CPU run, 54008701, ended in a memory-limit kill during sparse profile assembly at 36 GB RAM. Retry 54011943 requested 64 GB with the identical fitting configuration and reused every raw profile. It completed in 28 min 43 s with eight CPUs and zero GPUs. Process peak RSS was 49.9 GiB. The fitted release wrote about 1.77 GB, including all 8,500 compressed context records and the fitted model files. The original failure remains in the Slurm accounting.

## Workbench verification

Production Vite and the application TypeScript check passed. The nine deterministic Python tests passed. Chromium loaded the installed 8,500-document release under dark preference, selected real component and shared-gate traces, opened exact token anchors, switched methods, displayed eligible cross-model disagreement examples, and persisted a pattern note in browser storage. The 390-pixel viewport check found no horizontal overflow in the workspace. Screenshots and the exact check output are in the local artifact directory alongside the release manifest and Slurm accounting. The production bundle is available as a local build.

## Reproducibility

Base revision `7af6370ee4d8ff3083646097eb90e49b840bfdd2`. Experiment branch `codex/open-ended-discovery-3a`. Each prepared split and raw profile is sealed before use. The fitted release SHA-256 is `5bea08724e6fe942314a766d200eb2a50d2ff54fe20ec4462f1ad0bbfd6bbdc3`. The derived and locally installed Workbench release SHA-256 is `b2f77f09ed656ff9cfe559f4224c35d8eb0226686b988f16dfad36e9789c350a`. Slurm jobs verify hashes of the changed runner and all pinned configuration files before loading data. Profile-part assignment is by whole canonical pools. This preserves identical support grouping regardless of scheduling. No fit or dashboard loader accepts confirmation profiles.

- Data: `python -m aspd.multimodel.cli.prepare_open_ended --config configs/multimodel/aspd_v3/open_ended_3a_v1.yaml --output <new-cohort>`. Add `--canary` for the separate 256-document cohort.
- Profile: `slurm/multimodel/aspd_v31_open_ended_3a.sbatch` with the package's source and input seals. Use `open_ended_3a_v2.yaml` for widened profiling. Scaling requires a passing compatible canary and an explicit storage budget.
- Clustering: `python -m aspd.multimodel.cli.cluster_open_ended --config configs/multimodel/aspd_v3/open_ended_3a_v2.yaml --profile <sealed-parts> --output <new-release> --output-budget-bytes <budget>`.
- Frontend: `python -m aspd.multimodel.cli.publish_open_ended --release <new-release> --public multimodel_dashboard/public`. The publisher validates a complete release and uses content-addressed version directories. In the Workbench select **Open-ended Discovery** or use `?view=open-ended`.
- Raw matrices and selection criteria remain inspectable. Workbench notes are browser-local, keyed by release, checkpoint and pattern.

The experiment authorizes candidate discovery through Phase 3A. Shared gates, cluster assignments and agreement between attribution views each provide descriptive evidence. A universal mechanism requires an independent functional and internal causal test.
