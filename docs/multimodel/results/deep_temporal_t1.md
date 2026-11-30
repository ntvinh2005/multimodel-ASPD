# T1 · Implicit temporal interval construction

## Preparation and evidence status

The experiment uses Gemma 2, SmolLM2 and Granite 3.3 on the frozen ASPD v3.1 protocol for checkpoint step 61,036. The prior work motivates the tests. Experiment B localized cross-format month-message effects. Experiment C measured a local MLP interaction and left endpoint binding unresolved. C's sealed confirmation data was kept outside this investigation.

[Experiment B](https://github.com/ntvinh2005/multimodel-ASPD/blob/44f043f88a4eefff9145e8c7a98efe20a614a8c3/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md) · [Experiment C](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md)

The generator makes 10 discovery and 24 fresh confirmation families, with disjoint template families and underlying date signatures. Each prompt carries the exact canonical completed-source and query anchor, per-model token spans and IDs, literal answer tokens, and two forced-choice answer orders. Preparation verifies that every future query variant preserves the native source prefix. Literal scoring compares complete candidate log probabilities. Forced-choice scoring compares the two native labels and retains both orders. Free generation is outside the pilot. Bootstrap resamples families after averaging within family. Exact ties remain visible. This uses the observed paired candidate answers and a 0.5 forced-choice reference.

[Preparation manifest](deep-temporal-t1-assets/manifest.json) · [Balance and tokenization audit](deep-temporal-t1-assets/audit.json) · [Contrast inventory](deep-temporal-t1-assets/design.json)

## Comparisons and decision rules

T1 uses inclusive Gregorian calendar days. A single day has a count of one. Each month appears as an implicit period and as two written endpoints in text and ISO notation. A four-cell explicit comparison changes neither endpoint, only the start, only the end, or both. Separate matched intervals preserve duration while translating the dates. Day and year controls preserve one boundary while changing granularity. February covers common and leap years. A non-calendar product label reuses the exact month and year surface. The integer serial range uses the same inclusive count, which tests generic range handling without using the sealed C prompts.

- Pre-query access to both boundaries predicts selective start and end changes under cross-format counterfactual edits at the completed source. On-demand construction predicts effects primarily at later question-specific computation. Keeping the same tokenized prefix across future questions makes this timing test identifiable.
- Duration and granularity explanations predict alignment for equal-duration or same-granularity controls even when boundaries change. Shared computation between implicit and explicit cases additionally needs reciprocal effects and matched lexical controls. Linear decodability of a boundary from a month label supplies a weaker test because the label determines its boundary.
- For qualified operations, compare clean start-only, end-only, and joint explicit contrasts within each date family. Test relative representation changes and compare both target directions rather than assuming orthogonal boundary axes. Then test the same directional edit against both start and end questions and downstream duration or containment where competent.
- The C reuse seeds are Gemma L16 O/Up/Gate/Down MID:4089, SmolLM2 L08 O/Up/Gate/Down MID:4089 and Granite L18 Up/Down MID:4089. Their identities specify search locations. Functional reuse requires selective inferred-boundary effects above same-matrix active controls. New candidates can come from any covered layer and matrix.

Evidence for T1-H1 requires the edited boundary's internal response before the query to exceed the measured numerical floor and controls while the other boundary stays in its frozen equivalence band. Query-only selectivity leaves H2 viable. Equal-duration, granularity, implicit/explicit and non-calendar controls distinguish H3, H4 and H6. Joint local responses with a causal upstream inferred-boundary link would be needed for H5. No boundary equivalence band or circuit nomination is frozen yet.
