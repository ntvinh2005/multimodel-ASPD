# Experiment A.1 · Reanalysis of layer functional coherence

The two-pool BF16 canary shows that recomputing the feature-axis mean and scale increases **global** coherence for a majority of gates. The median paired z-score-minus-raw increase is **+0.538 PRE and +0.328 MID** across observed gates, and **+2.533 PRE and +2.372 MID** for gates with at least 20 clean firings. Holding the clean mean and scale fixed almost reproduces raw coherence. Within an individual model and in the highest physical-contribution stratum, the shift can go in either direction. The original BF16–FP32 precision decision remains `NO-GO`. [Measured tables and reproducibility](aspd_v31_layer_functional_coherence_a1_assets/README.md)

## Scope and estimands

The inputs are the sealed Experiment A numerical canary at commit `b6d891c9fb6949b11b6242a2230ea5507751d077` and its stage archive. The original whole-pool zero masks crossed all 24 model-layer inputs independently in PRE and MID, using 4,096 aligned anchors across 14 documents in two complete BatchTopK pools. Gemma uses L9–16, SmolLM2 L8–15, and Granite L16–23. These are zero-based physical layer indices. The reanalysis retains the original joint encoder and its clean-active populations, uses CPU only, and reads no pilot or sealed confirmation data. [Experiment A](https://github.com/ntvinh2005/multimodel-ASPD/blob/b6d891c9fb6949b11b6242a2230ea5507751d077/docs/multimodel/results/aspd_v31_layer_functional_coherence.md)

For each site $p$ and gate $i$, all four primary estimands use the same anchors $\mathcal A_{p,i}=\{\alpha:g_{p,\alpha,i}=1\}$. With $\Delta$ denoting masked minus clean for input $(n,\ell)$ and with site, anchor, and gate subscripts omitted on the right-hand side, the stage-specific estimands are

| Stage | Sensitivity $S_{p,i}^{(n,\ell)}$ |
| --- | --- |
| A · Raw projection | $\mathbb E_{\alpha\in\mathcal A_{p,i}} |\Delta a|$ |
| B · Z-score projection | $\mathbb E_{\alpha\in\mathcal A_{p,i}} |\Delta\widetilde a|$ |
| C · Relative continuous sparse code | $\mathbb E_{\alpha\in\mathcal A_{p,i}} [|\Delta g^s|/(g^s+10^{-8})]$ |
| D · Binary support | $\mathbb E_{\alpha\in\mathcal A_{p,i}} |\Delta g|$ |

Stage D is the proportion of clean firings lost under each mask. A gate can have an observed zero loss under all 24 masks and an undefined binary coherence ratio. Eq. 5 of *fmxcoders* averages the absolute relative activation change with $\epsilon=10^{-8}$ over $x\sim D$. Appendix A.5 describes a 10-million-token held-out evaluation. Their reported expectation has no clean-active restriction. Stage C applies the same relative-response form to the nonnegative Multimodel ASPD sparse code on clean-active anchors only. This changes the evaluation population and avoids weighting clean zeros by the reciprocal epsilon. [fmxcoders, Eq. 5 and Appendix A.5](https://arxiv.org/html/2605.09438v1)

For a scope $L$ of model-layer inputs, $c_{p,i}(L)=\sum_{(n,\ell)\in L}S_{p,i}^{(n,\ell)}/\max_{(n,\ell)\in L}S_{p,i}^{(n,\ell)}$. Its ceiling is 24 globally and 8 within a model. Zero, nonfinite, and unresolved denominators are undefined. The z-score stage retains the Experiment A same-geometry rule $10\max(10^{-7},\text{clean replay floor})$. The archived independent same-geometry replay differences were zero at all saved stages. For the other stages and the fixed-normalization diagnostic, a positive denominator is sufficient for a **descriptive** ratio. No cross-precision raw, sparse-code, binary, or fixed-normalization agreement was calibrated. The z-score precision canary found only 11.2–13.3% of effects above ten times the BF16–FP32 disagreement against a required 75%. The normalized-stage floor is applied only to that stage here.

## Coherence by bank and stage

Each row gives the median and the 5th–95th percentiles of global coherence on all observed gates, the percentage at or below 2 among defined ratios, and the 5th/median/95th percentiles of $\max_{n,\ell}S$. The maximum-sensitivity distribution includes observed zeros. Sparse-code and binary values are fractions. Raw values are projection-logit units. Z-score and fixed-clean values are standardized-logit units.

| Bank | Stage | Defined | Coherence median [P5, P95] | ≤2 | Max sensitivity P5 / median / P95 | Median for ≥20 firings |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PRE | Raw | 7,455 | 10.609 [7.789, 12.675] | 0% | 1.639 / 2.118 / 3.250 | 10.957 |
| PRE | Z-score | 7,455 | 11.212 [5.514, 16.641] | 0.013% | 0.002316 / 0.004451 / 0.014870 | 13.542 |
| PRE | Relative code | 7,455 | 10.232 [4.257, 15.124] | 0.523% | 0.07985 / 0.2974 / 1.000 | 12.062 |
| PRE | Binary support | 6,749 | 9.667 [2.667, 15.000] | 4.697% | 0 / 0.2581 / 1.000 | 11.000 |
| PRE | Fixed clean | 7,455 | 10.609 [7.784, 12.679] | 0% | 0.01608 / 0.02022 / 0.03108 | 10.955 |
| MID | Raw | 7,420 | 11.037 [8.300, 13.280] | 0% | 1.568 / 2.000 / 3.000 | 11.331 |
| MID | Z-score | 7,420 | 11.469 [5.973, 16.880] | 0% | 0.002184 / 0.004416 / 0.013180 | 13.777 |
| MID | Relative code | 7,420 | 10.256 [4.423, 15.112] | 0.606% | 0.07603 / 0.2956 / 1.000 | 11.931 |
| MID | Binary support | 6,804 | 9.667 [3.000, 15.000] | 4.556% | 0 / 0.2609 / 1.000 | 10.833 |
| MID | Fixed clean | 7,420 | 11.043 [8.300, 13.273] | 0% | 0.01537 / 0.01924 / 0.02882 | 11.338 |

PRE had 737 unobserved gates and MID had 772. There were 2,108 PRE and 2,122 MID gates with at least 20 clean firings. Of these, 2,086 PRE and 2,103 MID had nonzero binary sensitivity. Binary sensitivity was zero under every mask for 706 observed PRE and 616 observed MID gates. Among gates with ≥20 firings, raw, z-score, relative-code, and fixed-clean coherence ≤2 occurred in zero gates in either bank. The binary rate was 0.479% PRE and 0.333% MID among defined ratios in this cohort. Full distributions, including absolute-sensitivity distributions for each cohort and scope, accompany the report.

The within-model medians below show all observed gates with a defined ratio. Comparable medians on the ≥20 cohort are in the machine-readable summary. Within-model z-score versus raw shifts have different signs in Gemma and Granite. In SmolLM2 PRE, the sign changes when restricting to ≥20 clean firings.

| Bank | Model | Raw | Z-score | Relative code | Binary | Fixed clean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PRE | Gemma | 5.913 | 4.936 | 4.232 | 4.000 | 5.918 |
| PRE | SmolLM2 | 5.000 | 4.821 | 4.295 | 4.000 | 4.988 |
| PRE | Granite | 4.842 | 5.324 | 4.340 | 4.000 | 4.844 |
| MID | Gemma | 5.907 | 4.993 | 4.198 | 4.000 | 5.910 |
| MID | SmolLM2 | 5.466 | 4.885 | 4.271 | 4.000 | 5.466 |
| MID | Granite | 4.885 | 5.307 | 4.292 | 4.000 | 4.879 |

Physical contribution quartiles use the original average normalized contribution on clean-active anchors across the physical matrices controlled by each bank. In ascending quartile order, PRE raw medians were 10.625, 10.958, 10.765, 9.798 and z-score medians were 11.302, 13.052, 11.891, 8.319. MID raw medians were 11.144, 11.377, 11.123, 10.310 and z-score medians were 11.378, 13.293, 12.141, 8.917. The highest-contribution quartile had lower normalized coherence in both banks. These strata show that a global shift can obscure behavior among stronger physical contributors.

## Normalization and selection

Let $\mu_c$ and $\sigma_c=\sqrt{\operatorname{Var}_i(a_c)+\epsilon_z}$ be the clean per-anchor feature-axis statistics. Standardizing the masked and clean raw logits with those same statistics gives the fixed-normalization change

$$
F=\frac{a_m-\mu_c}{\sigma_c}-\frac{a_c-\mu_c}{\sigma_c}=\frac{\Delta a}{\sigma_c},
\qquad R=\Delta\widetilde a-F.
$$

The archive retains the clean-active sums of $F$, $|F|$, $R$, and $|R|$. Signed closure residuals were below $8\times10^{-9}$ in both banks after aggregation. $R$ contains the effects of updating mean and scale, plus arithmetic rounding. Their individual effects cannot be recovered from the retained sums. Mean absolute $F/R/\Delta\widetilde a$ was 0.00916/0.00822/0.00214 in PRE and 0.00911/0.00819/0.00212 in MID, weighted by clean firings. The magnitudes show substantial cancellation after recentering and rescaling. Absolute effects cannot be added across those terms.

The comparisons below use the intersection of eligible gates for each pair. All observed gates were eligible for the three global comparisons shown. For each pair, higher, lower and ties use an absolute tolerance of $10^{-10}$ coherence units. Quantiles describe dispersion across gates on the same pools. Gates share documents and BatchTopK competition.

| Bank | Cohort | Comparison | Δ median [P5, P95] | Higher / lower / tied |
| --- | --- | --- | ---: | ---: |
| PRE | Observed | Z-score − raw | +0.538 [−3.704, +5.667] | 4,214 / 3,241 / 0 |
| MID | Observed | Z-score − raw | +0.328 [−3.907, +5.473] | 3,995 / 3,425 / 0 |
| PRE | ≥20 | Z-score − raw | +2.533 [−2.757, +6.932] | 1,650 / 458 / 0 |
| MID | ≥20 | Z-score − raw | +2.372 [−3.069, +6.919] | 1,635 / 487 / 0 |
| PRE | Observed | Fixed clean − raw | 0.000 [−0.081, +0.088] | 3,740 / 3,659 / 56 |
| MID | Observed | Fixed clean − raw | 0.000 [−0.080, +0.081] | 3,652 / 3,683 / 85 |
| PRE | Observed | Z-score − fixed clean | +0.540 [−3.697, +5.663] | 4,215 / 3,240 / 0 |
| MID | Observed | Z-score − fixed clean | +0.330 [−3.909, +5.491] | 3,989 / 3,431 / 0 |

The median relative-code-minus-z-score paired difference was −1.037 PRE and −1.386 MID. The median maximum relative change was about 30% in either bank and about 22% in the ≥20 cohort. Sparse-code changes therefore give a more concentrated layer profile than the standardized logits on these pools, with a distinct response to support changes. Binary loss gives the largest share of highly concentrated ratios and has more undefined cases.

ReLU barely changed the clean-active mean absolute z-score effect in this archive. The mean absolute effect increased from 0.00214 to 0.00672 PRE and from 0.00212 to 0.00734 MID when reading the unscaled continuous sparse code after BatchTopK. In the signed comparison, the mean extra post-ReLU score removed by selection was 0.00458 PRE and 0.00522 MID. On clean-active entries $g^s_c=[\widetilde a_c]_+$, so $\Delta g^s-\Delta[\widetilde a]_+=-[\widetilde a_m]_+(1-g_m)$. Comparing the masked score to the frozen clean threshold retained 90.59% PRE and 90.50% MID of clean-active entries, with no ties there. Reranking the whole masked pool retained 90.80% PRE and 90.63% MID. This identifies the net effect of recomputing the selection threshold on clean-support retention. Per-entry transitions attributable to threshold competition cannot be reconstructed from the aggregate ledger. The count previously labeled `effective_dictionary_size` is now labeled **observed active features** in new exports, with separate per-pool and across-pool fields. The original sealed artifacts retain their original schema.

## Aggregation order and interpretability

Exact anchor-first coherence is recoverable for four archived examples, containing 142 PRE and 151 MID clean-active gate-anchor instances. Only four gates per bank have multiple resolved examples for each of the raw, normalized, and relative-code stages. No gate has multiple resolved binary examples. On those very small intersections, the median difference between averaging sensitivities first and averaging anchor coherence first was +0.296/+0.292 for raw, +2.148/+0.727 for z-score, and +1.345/+0.294 for relative code (PRE/MID). Fixed-normalization anchor data and the full per-anchor intervention tensor were not retained.

A second comparison uses the exact per-document clean-active normalized-logit accumulators. Both orders use the same resolved document rows per gate, weighted by clean-active counts. Averaging sensitivities before coherence raised the median paired score by **+1.614 PRE** (6,322 gates) and **+1.746 MID** (6,296 gates). The dominant layer changed across documents for 5,986 of these PRE gates and 6,025 MID gates. Three gates in each bank had coherence ≤2 in at least one resolved document and global coherence >2 after aggregation. These results show context heterogeneity at document resolution. They cannot establish its prevalence at individual anchors or at other stages. The original normalized-only document-bootstrap intervals remain available, conditional on the observed pools. The archive lacks document-level deltas for the full stage comparison, so no document-bootstrap interval is assigned to the paired normalization shift.

The checkpoint-matched common-rule balanced accuracy has partial Spearman coefficients controlling firing frequency and contribution of +0.018/+0.072 for raw, +0.034/−0.016 for normalized, +0.191/+0.084 for relative code, and +0.204/+0.043 for binary (PRE/MID). These are small, selected nonhuman evaluation samples with 73–78 contributing gates per bank, depending on stage. Intruder scores have documented position bias and remain unvalidated. Stage comparisons give no reliable evidence that coherence predicts interpretability. Intervention-case archives do not provide a comparable negative sample for a mechanistic association.

## Decision

Recomputing z-score normalization can inflate the global descriptive coherence that would be estimated from raw projection logits on these pools. Raw logits appear more concentrated globally, but their global ≤2 rate was zero in both banks. Concentration depends on the stage, scope, and gate cohort. The Stage C results support investigating normalization and support separately in the design of a future diagnostic. There is sufficient reason to keep stochastic layer masking open as a research hypothesis. The current evidence is insufficient to authorize its introduction in training or to dismiss it. This assay measures sensitivity in the frozen ASPD encoder. It does not establish layer importance in the native model, interpretability gains or universal mechanisms.

The Workbench comparison uses the published A.1 data under `?view=layer-coherence`, beside the original Experiment A views when the original release is mounted. Choose PRE or MID, a global or model-specific scope, and a clean-firing cohort. Histograms share a count scale. The gate lookup exposes stage coherence and maximum sensitivity with units, and the paired table records the direction of normalization changes.

## Verification

Nine focused Python tests passed with `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m pytest -q tests/test_layer_functional_coherence.py tests/test_layer_functional_coherence_a1.py`. The release build and production TypeScript check passed. Chromium loaded the sealed artifacts in both banks, changed the analysis scope and firing cohort, resolved a gate lookup, and exercised the original measured context and reconstruction views.

A second CPU run reproduced the three measured payload files, manifest and completion seal byte-for-byte. The canary’s historical Slurm job ID is recorded for provenance. Reanalysis did not use a GPU.
