# T1 · Implicit temporal interval construction

## Summary

Gemma and Granite reliably retrieved the two boundaries of an implicit month under both answer formats in discovery. Those results leave open whether the boundaries were available before the question or constructed on demand. At the completed source, Experiment C's shared MID:4089 fired much more often for explicit intervals and integer ranges than for implicit months. The strongest evidence in this pilot points to different component recruitment across two ways of stating the same interval. It does not establish which computation constructs the boundaries.

## Preparation and evidence status

The experiment uses Gemma 2, SmolLM2 and Granite 3.3 on the frozen ASPD v3.1 protocol for checkpoint step 61,036. The prior work motivates the tests. Experiment B localized cross-format month-message effects. Experiment C measured a local MLP interaction and left endpoint binding unresolved. C's sealed confirmation data was kept outside this investigation.

[Experiment B](https://github.com/ntvinh2005/multimodel-ASPD/blob/44f043f88a4eefff9145e8c7a98efe20a614a8c3/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md) · [Experiment C](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md)

The generator makes 10 discovery and 24 fresh confirmation families, with disjoint primary temporal templates and date signatures. Each prompt carries the exact canonical completed-source and query anchor, per-model token spans and IDs, literal answer tokens, and two forced-choice answer orders. Preparation verifies that every future query variant preserves the native source prefix. Literal scoring compares complete candidate log probabilities. Forced-choice scoring compares the two native labels and retains both orders. Free generation is outside the pilot. Bootstrap resamples families after averaging within family. Exact ties remain visible. This uses the observed paired candidate answers and a 0.5 forced-choice reference.

[Preparation manifest](deep-temporal-t1-assets/manifest.json) · [Balance and tokenization audit](deep-temporal-t1-assets/audit.json) · [Contrast inventory](deep-temporal-t1-assets/design.json)

## Comparisons and decision rules

T1 uses inclusive Gregorian calendar days. A single day has a count of one. Each month appears as an implicit period and as two written endpoints in text and ISO notation. A four-cell explicit comparison changes neither endpoint, only the start, only the end, or both. Separate matched intervals preserve duration while translating the dates. Day and year controls preserve one boundary while changing granularity. February covers common and leap years. A non-calendar product label reuses the exact month and year surface. The integer serial range uses the same inclusive count, which tests generic range handling without using the sealed C prompts.

- Pre-query access to both boundaries predicts selective start and end changes under cross-format counterfactual edits at the completed source. On-demand construction predicts effects primarily at later question-specific computation. Keeping the same tokenized prefix across future questions makes this timing test identifiable.
- Duration and granularity explanations predict alignment for equal-duration or same-granularity controls even when boundaries change. Shared computation between implicit and explicit cases additionally needs reciprocal effects and matched lexical controls. Linear decodability of a boundary from a month label supplies a weaker test because the label determines its boundary.
- For qualified operations, compare clean start-only, end-only, and joint explicit contrasts within each date family. Test relative representation changes and compare both target directions rather than assuming orthogonal boundary axes. Then test the same directional edit against both start and end questions and downstream duration or containment where competent.
- The C reuse seeds are Gemma L16 O/Up/Gate/Down MID:4089, SmolLM2 L08 O/Up/Gate/Down MID:4089 and Granite L18 Up/Down MID:4089. Their identities specify search locations. Functional reuse requires selective inferred-boundary effects above same-matrix active controls. New candidates can come from any covered layer and matrix.

Evidence for T1-H1 requires the edited boundary's internal response before the query to exceed the measured numerical floor and controls while the other boundary stays in its frozen equivalence band. Query-only selectivity leaves H2 viable. Equal-duration, granularity, implicit/explicit and non-calendar controls distinguish H3, H4 and H6. Joint local responses with a causal upstream inferred-boundary link would be needed for H5. No boundary equivalence band or circuit nomination is frozen yet.

## Discovery behavior

Each model was measured across 10 matched families. The percentages average families, with ties counted as half and listed separately in the artifacts. Brackets give a 95% percentile interval resampling whole families. The integer counts give strict wins over the specified alternative. They exclude the tie adjustment. A fixed forced-choice label scores 50%. The discovery screen requires both scoring modes to reach 80% with lower interval bounds above 50%.

| Model | Operation | Literal continuation | Forced choice, both orders | Pass |
|---|---|---|---|---|
| Gemma 2 | start | 100.0% [100.0%–100.0%], 80/80 | 100.0% [100.0%–100.0%], 160/160 | Yes |
| Gemma 2 | end | 93.8% [88.8%–98.8%], 75/80 | 93.8% [90.0%–96.9%], 149/160 | Yes |
| Gemma 2 | duration | 96.2% [92.5%–100.0%], 77/80 | 43.1% [37.5%–48.8%], 55/160 | No |
| Gemma 2 | contains | 50.0% [20.0%–80.0%], 40/80 | 50.0% [20.0%–80.0%], 80/160 | No |
| SmolLM2 | start | 100.0% [100.0%–100.0%], 80/80 | 50.0% [50.0%–50.0%], 80/160 | No |
| SmolLM2 | end | 95.0% [91.2%–98.8%], 76/80 | 50.0% [50.0%–50.0%], 80/160 | No |
| SmolLM2 | duration | 85.6% [78.1%–92.5%], 68/80 | 50.0% [50.0%–50.0%], 80/160 | No |
| SmolLM2 | contains | 79.4% [58.1%–96.9%], 59/80 | 50.0% [50.0%–50.0%], 80/160 | No |
| Granite 3.3 | start | 98.8% [96.2%–100.0%], 79/80 | 100.0% [100.0%–100.0%], 160/160 | Yes |
| Granite 3.3 | end | 96.2% [92.5%–100.0%], 77/80 | 85.9% [78.1%–93.4%], 137/160 | Yes |
| Granite 3.3 | duration | 80.0% [72.5%–87.5%], 64/80 | 34.7% [20.9%–48.8%], 55/160 | No |
| Granite 3.3 | contains | 56.2% [33.1%–78.1%], 43/80 | 50.0% [20.0%–80.0%], 80/160 | No |

## Discovery resource usage

| Model | Scorer seconds | Peak reserved GPU GiB | Peak process RSS GiB | Raw artifact MiB |
|---|---:|---:|---:|---:|
| Gemma 2 | 156.17 | 5.12 | 5.56 | 2.24 |
| SmolLM2 | 105.37 | 3.40 | 4.10 | 2.22 |
| Granite 3.3 | 160.15 | 4.75 | 5.57 | 2.24 |

This screen measured 4,110 prompts per model, 12,330 total. It retains 24 fresh confirmation families with 9,864 prepared prompts. No confirmation model run was launched. Gemma and Granite qualify for boundary retrieval under both answer representations, including the harder end boundary. SmolLM2's high literal scores coexist with chance performance on both label orders. No model met the duration or containment screen. The near-perfect start scores deserve caution because the first day of an implicit month is always 1. Strong end retrieval establishes competence to test. It remains compatible with on-demand derivation from month and year.

## Gemma native source and query localization

Job `53449698` exported native decoder block outputs for 280 end-query prompts. The source vectors came from a separate forward ending before the question. The 1,060 state records include exact native positions, token IDs, and canonical anchor IDs at the source, question, and available fields. The driver took 85.65 seconds and used 5.09 GiB of peak reserved GPU memory. The compressed raw artifact directory was approximately 115 MiB. The artifact manifest pins the full native state tensor and the model and tokenizer hashes are inherited from the sealed preparation.

For each family, compare the cosine similarity of the implicit period state to a cross-format explicit interval with the original boundary against a matched interval with one altered boundary. This is an exploratory within-model diagnostic. Averaging across families gives the layer curve and intervals below. The start plot uses the same forward for the end task, so its query panel is an end query. All source panels end before that query. A positive curve can arise from shared textual, date, or position information.

![Exploratory T1 Gemma cross-format cosine advantages](deep-temporal-t1-assets/gemma-native-boundary-contrasts.png)

- **Start boundary.** Nine layers in the textual-to-ISO comparison and ten in the ISO-to-textual comparison had positive pre-question intervals at the nominal per-layer 95% level. These are uncorrected exploratory comparisons across layers. The contrast cannot separate the first-day rule from an independently stored start boundary.
- **End boundary.** The ISO-to-textual comparison had nine nominally positive pre-question layers. The reverse comparison had none. The effect also depended on format at the query. The pilot did not yield a stable bidirectional end-boundary contrast to freeze for interchange.
- **Numerical reliability.** Of 280 completed-source states, 220 matched the full-forward counterpart exactly. In 60 cases, shorter versus longer BF16 forwards changed at least one coordinate, with a maximum absolute difference of 16 raw units. This comparison changes tensor shape. It is a warning for exact validation and gives no evidence that a later question changed a causally masked source state. The localization report uses the question-free source vectors. A causal follow-up would require same-backend, same-shape clean and edited passes with measured reconstruction error.

## ASPD component observations and Experiment C reuse

Job `53450090` measured 170 exact completed-source anchors and 637 rank-one components across the three models. The source inputs ended before the question. Each discovery family stayed together within one of four natural 2,048-anchor pools. The export includes each pool's ordered task and background anchor IDs, binary support, continuous selected gate activation, signed coefficients, contribution magnitudes, matrix normalization scales, and pooled pre-projection PRE–MID references. The recorded peak reservation was 58.32 GiB on one B200, and peak process RSS was 5.87 GiB. Scorer wall time was 273.24 seconds, and Slurm wall time was 4m46s. Scientific outputs occupy about 2.2 MiB, excluding the stream database.

| Completed-source context | Shared MID:4089 support | Independent families with support |
|---|---:|---:|
| Matched implicit month | 3/20 | 3/10 |
| Explicit interval with both original boundaries | 20/20 | 10/10 |
| Explicit single-boundary edits, joint edits, and equal-width shifted intervals | 80/80 | 10/10 |
| Inclusive integer range | 10/10 | 10/10 |
| Single day at original month end | 0/20 | 0/10 |
| Product label with the same period text | 0/20 | 0/10 |

The three implicit activations were at ISO year–month endings in August 2001, November 2005 and December 2007. The matched textual implicit variants were all inactive. The same shared-gate event applies to every model. The component contributions below are distinct model-specific measurements, averaged over all matched anchors including inactive measured zeros.

| Exact Component C seed | Implicit month | Equivalent explicit interval | Integer range |
|---|---:|---:|---:|
| Gemma L16 MLP Down/MID:4089 | 0.00243 | 0.35147 | 0.42985 |
| SmolLM2 L08 MLP Down/MID:4089 | 0.00594 | 0.19706 | 0.05833 |
| Granite L18 MLP Down/MID:4089 | 0.01544 | 0.23661 | 0.26228 |

The normalized magnitudes favor explicit completed ranges for these components. At the few active implicit sites, mean magnitudes were 0.01623, 0.03961 and 0.10292, respectively. Three independent families supply too little support for a cross-format Experiment C reuse claim. The integer result is also a counterexample to temporal specificity. Positional and lexical explanations remain because the matched implicit and explicit renderings end in different token sequences.

The exploratory full-component comparison retained 19 Gemma, 27 SmolLM2, and 10 Granite rows that were nonzero in at least six implicit families and had positive nominal paired intervals against both the equivalent explicit interval and the product-label comparison. These intervals are uncorrected across a discovery search. The table shows the row per model with the largest implicit-minus-explicit mean. Higher contribution can reflect a month–year format or contextual cue. The results do not distinguish boundary construction from those alternatives.

| Exact discovery component | Implicit minus explicit | Implicit minus product label |
|---|---:|---:|
| Gemma L13 V/PRE:7037 | 0.14118 | 0.07193 |
| SmolLM2 L08 V/PRE:6981 | 0.35897 | 0.02204 |
| Granite L17 K/PRE:4312 | 0.08569 | 0.05560 |

No T1 Taylor graphs or isolated boundary interventions were run. Existing C edges are tied to their C anchors. None can be attributed to these T1 source states. The independent split is still unmeasured, which leaves every component short of the cross-model OT coverage requirement.

[Measured ASPD anchors and arrays](deep-temporal-t1-assets/components-source-v1/) · [Seed and full component contrasts](deep-temporal-t1-assets/component-conditions-plus-contrasts-v1.json)

## Evidence by hypothesis

| Hypothesis | Pilot status |
|---|---|
| T1-H1 · Both boundaries stored before the question | Unresolved. Gemma’s exploratory start contrast is more consistent across formats than its end contrast. There is no selective boundary edit, restoration, or joint validation. |
| T1-H2 · Boundaries derived on demand | Remains viable. Clean end retrieval does not distinguish delayed derivation from a pre-existing representation. |
| T1-H3 · Period identity, granularity, or duration | Unresolved. Cross-format similarities can reflect period identity. Duration preference was sensitive to answer format. |
| T1-H4 · Implicit and explicit computation differ | Unresolved. Cross-format source profiles differ by comparison direction. This does not identify the computational cause. |
| T1-H5 · Reuse of Experiment C | The C components favor explicit completed ranges over implicit months. Reuse for implicit boundary construction remains unresolved. |
| T1-H6 · Lexical, numerical, or syntactic shortcuts | Still plausible. The start answer follows a constant day rule; source position, wording and question effects remain relevant. |

## Reproduction

The frozen T1 screen revision is `a5016645d90a0db25d2799277ccc7b9ce8c80183`. The discovery jobs were `53449110` (Gemma, 2m45s), `53449108` (SmolLM2, 1m54s), and `53449109` (Granite, 3m12s). The two-family Gemma timing job `53448482` took 61 seconds, including 36.78 seconds in the scorer. The Gemma localization revision was `dfe5d49af99c498f19d1caed01a4871dcc1df640`. Its Slurm wall time was 1m39s. These native jobs each requested one B200 and four CPU cores.

```bash
ROOT=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/deep-temporal-artifacts
CFG=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
"$PY" -m aspd.multimodel.cli.evaluate_deep_temporal prepare --config "$CFG" --output /path/to/new-preparation
"$PY" -m aspd.multimodel.cli.summarize_deep_temporal --prepared "$ROOT/t1/prepared-v3" \
  --screen "$ROOT/t1/screen-gemma-v1" --output /path/to/gemma-summary.json
"$PY" -m aspd.multimodel.cli.contrast_deep_temporal --localization "$ROOT/t1/localize-gemma-end-v1" \
  --output /path/to/gemma-native-contrasts.json
"$PY" -m aspd.multimodel.cli.summarize_deep_temporal_components --measurements "$ROOT/t1/components-source-v1" \
  --output /path/to/component-contrasts.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m pytest -q tests/test_deep_temporal.py \
  tests/test_deep_temporal_localization.py tests/test_deep_temporal_reporting.py
```

The launchers in `slurm/multimodel/aspd_v31_deep_temporal_*.sbatch` record the frozen setup for discovery scoring, native localization, and component observation. The published bundles include the sealed preparation metadata, exact discovery examples, per-model raw scores, and family-level aggregates. T1’s focused local suite passed 10 tests, with one T2-only case skipped. The GitHub archives compress JSONL files. Verify their decompressed bytes against the SHA-256 of the original filename in each manifest. The large native state tensor stays in the run root at `t1/localize-gemma-end-v1/states.npz`; its hash is in the published original manifest.

[Preparation and discovery artifacts](deep-temporal-t1-assets/) · [Native localization manifest](deep-temporal-t1-assets/localize-gemma-end-v1/manifest.json) · [Native layer curves](deep-temporal-t1-assets/representation-contrasts-gemma-end-v1.json)
