# T2 · Temporal reference frame transformation

## Preparation and evidence status

The experiment uses Gemma 2, SmolLM2 and Granite 3.3 on the frozen ASPD v3.1 protocol for checkpoint step 61,036. The prior work motivates the tests. Experiment B localized cross-format month-message effects. Experiment C measured a local MLP interaction and left endpoint binding unresolved. C's sealed confirmation data was kept outside this investigation.

[Experiment B](https://github.com/ntvinh2005/multimodel-ASPD/blob/44f043f88a4eefff9145e8c7a98efe20a614a8c3/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md) · [Experiment C](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md)

The generator makes 10 discovery and 24 fresh confirmation families, with disjoint primary temporal templates and date signatures. Each prompt carries the exact canonical completed-source and query anchor, per-model token spans and IDs, literal answer tokens, and two forced-choice answer orders. Preparation verifies that every future query variant preserves the native source prefix. Literal scoring compares complete candidate log probabilities. Forced-choice scoring compares the two native labels and retains both orders. Free generation is outside the pilot. Bootstrap resamples families after averaging within family. Exact ties remain visible. This uses the observed paired candidate answers and a 0.5 forced-choice reference.

[Preparation manifest](deep-temporal-t2-assets/manifest.json) · [Balance and tokenization audit](deep-temporal-t2-assets/audit.json) · [Contrast inventory](deep-temporal-t2-assets/design.json)

## Comparisons and decision rules

The pilot uses explicitly specified reference dates and signed within-month shifts. It contains a two-by-two reference and offset grid, opposite-direction equivalent formulations with the same target, and absolute counterparts for the resulting target dates. Matching controls use the same integers for ordinary arithmetic and product identifiers. Relative prefixes omit the resulting date. The two donor prefixes and their respective answers omit the joint target. The joint relative and explicit cells are retained as clean comparison targets and excluded from fitting. Reference, offset magnitude, direction and target each have a separate behavioral task. Date answers use text and ISO formats.

- Reference-only and offset-only interventions must affect distinct input messages or verified component groups. The source spans have separate native token coordinates. The recipient's routing stays clean during content replacement. The local replay records changes through native O, the layer's MLP, and its residual output. Co-activation alone cannot establish independent operands.
- Given four clean target readouts in one family, the joint response must track the target implied by both edits and beat the recipient and both donor alternatives. Report the signed natural-target projection and off-axis change. Restoring either operand must reduce the joint effect in the predicted direction above the measured floor. The independently evaluated joint cell supplies the target vector.
- Retaining a separable reference and offset supports T2-H1. Recombination at a receiver supports H2. Reciprocal relative/absolute transfer before the question supports H3. Only query-local results leave H4 viable. Integer and identifier controls address H5 and H7. Month and year boundary crossing, including backward carry, enters a separately frozen extension after suitable competence is demonstrated.
- Gemma L22 H1, SmolLM2 L21 H2 and Granite L33 H27 are Experiment B candidate receivers. An intervention must measure a path from computed target information to those receivers before attributing T2 behavior to a previously studied head.

The prepared operand replay computes all four arms and both restorations, checks changes outside the receiver and validates native output projection superposition on small fixtures. It does not infer an operand site or measure an actual recombination by itself.

## Corrected behavioral split and benchmark

The first T2 screen used only one distractor per target. Forward shifts always paired the correct answer with a later distractor, and backward shifts paired it with an earlier distractor. Date ordering could therefore solve the candidate comparison without computing the target. The exploratory screen is preserved for throughput analysis. It is excluded from competence screening and circuit nomination.

The corrected preparation includes both an earlier and a later distractor for each reference, offset magnitude and target comparison. Each forced-choice pair also appears in both label orders. The initial Gemma timing benchmark used two exploratory families. Slurm job 53448500 completed in 55 seconds, with 31.92 seconds in the scorer and 5.12 GiB of peak reserved GPU memory. All eight question-prefix checks agreed with the native source-only forward to the recorded precision.

[Gemma benchmark artifacts](deep-temporal-t2-assets/benchmark-gemma/)
