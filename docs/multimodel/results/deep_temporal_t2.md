# T2 · Temporal reference frame transformation

## Summary

The revised pilot found strong literal relative-date preferences in all three models. Relative-date performance fell to 52–55% with the answer labels counterbalanced. Gemma and Granite retained 100% on the matched literal and forced-choice absolute-date controls. Granite passed the simpler offset task in both scoring modes. These results narrow the mechanistic claim to operand retrieval. Target construction, absolute–relative interchange, and ASPD circuit attribution are unresolved.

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

## Discovery behavior

Each model was measured across 10 matched families. The percentages average families, with ties counted as half and listed separately in the artifacts. Brackets give a 95% percentile interval resampling whole families. The integer counts give strict wins over the specified alternative. They exclude the tie adjustment. A fixed forced-choice label scores 50%. The discovery screen requires both scoring modes to reach 80% with lower interval bounds above 50%.

| Model | Operation | Literal continuation | Forced choice, both orders | Pass |
|---|---|---|---|---|
| Gemma 2 | reference | 87.0% [78.5%–95.5%], 174/200 | 26.6% [20.0%–32.9%], 100/400 | No |
| Gemma 2 | offset | 88.2% [79.8%–95.5%], 176/200 | 63.6% [53.2%–73.1%], 247/400 | No |
| Gemma 2 | direction | 100.0% [100.0%–100.0%], 100/100 | 100.0% [100.0%–100.0%], 200/200 | Yes |
| Gemma 2 | target | 96.0% [92.0%–99.0%], 192/200 | 55.1% [51.6%–58.5%], 213/400 | No |
| SmolLM2 | reference | 84.0% [77.0%–91.5%], 168/200 | 55.1% [50.8%–60.4%], 219/400 | No |
| SmolLM2 | offset | 98.2% [95.8%–100.0%], 195/200 | 49.7% [49.0%–50.5%], 198/400 | No |
| SmolLM2 | direction | 68.5% [49.5%–86.0%], 67/100 | 82.8% [75.2%–89.2%], 164/200 | No |
| SmolLM2 | target | 89.5% [79.5%–97.0%], 179/200 | 51.9% [50.3%–53.9%], 207/400 | No |
| Granite 3.3 | reference | 91.0% [86.0%–96.0%], 182/200 | 52.8% [49.9%–55.4%], 209/400 | No |
| Granite 3.3 | offset | 99.5% [98.5%–100.0%], 199/200 | 90.4% [82.5%–96.6%], 360/400 | Yes |
| Granite 3.3 | direction | 100.0% [100.0%–100.0%], 100/100 | 100.0% [100.0%–100.0%], 200/200 | Yes |
| Granite 3.3 | target | 96.5% [92.0%–99.5%], 193/200 | 54.9% [51.1%–58.6%], 216/400 | No |

## Discovery resource usage

| Model | Scorer seconds | Peak reserved GPU GiB | Peak process RSS GiB | Raw artifact MiB |
|---|---:|---:|---:|---:|
| Gemma 2 | 130.46 | 5.12 | 5.55 | 1.58 |
| SmolLM2 | 63.04 | 3.40 | 4.09 | 1.57 |
| Granite 3.3 | 122.76 | 4.75 | 5.53 | 1.59 |

The corrected screen contains 2,940 prompts per model, 8,820 total. There are 7,056 prepared confirmation prompts in 24 fresh families. No model was run on those families. Gemma and Granite scored 200/200 on literal absolute-date recall and 400/400 on its forced-choice arms. SmolLM2 scored 200/200 and 200/400, respectively. The ordinary integer-arithmetic controls were near the fixed-label reference on forced choice for all three models. The drop for relative dates is therefore meaningful for this prompt protocol, while the arithmetic and SmolLM2 failures limit its interpretation.

## Granite offset localization

Job `53450421` measured 200 literal offset prompts from the same 10 discovery families. It recorded 1,000 native position records covering the reference, offset, direction, completed source and query. Opposite foil variants share the same literal prompt. Their states were checked for equality and contribute only once to each matched contrast. The question-free source states agreed with the corresponding full forwards for all 200 completed-source records at the recorded precision. The driver took 99.15 seconds, with a Slurm wall time of 1m53s. It used 4.74 GiB peak reserved GPU memory and 5.56 GiB process RSS, and produced roughly 147 MiB of raw artifacts.

The matched contrast compares the base expression to a cross-format expression with the same offset and changed reference, and compares that advantage against a same-reference expression with a changed offset. At the completed source, 39 of 40 layers had nominal positive family-bootstrap intervals from the textual side and 38 of 40 from the ISO side. The last-layer cosine advantages were +0.0093 and +0.0105. These are exploratory per-layer comparisons. Both sides of the positive comparison reuse the same offset numeral. Lexical identity can therefore contribute to the result. The final query explicitly asks for the offset, which makes its representation different from a target-date query.

Another contrast keeps the correct target date and the offset magnitude fixed while reversing direction and changing the reference. At the completed source, this counterfactual was less similar than the matched same-direction comparison. Last-layer differences were −0.0642 and −0.0651. The source-final native token is also the explicit direction marker. Strong direction-word effects are expected there. The result cannot rule out target information in another subspace or position.

These measurements concern operand sensitivity. Candidate boundary-crossing tests, ASPD decomposition of T2, Semantic OT correspondence, target recombination, and temporal arithmetic interventions remain unqualified by the pilot. A later causal test would first need matched behavior robust to answer format, then a discovery-frozen readout and matched active controls.

[Granite localization manifest and native coordinates](deep-temporal-t2-assets/localize-granite-offset-v1/) · [All native layer contrasts](deep-temporal-t2-assets/representation-contrasts-granite-offset-v1.json)

## Evidence by hypothesis

| Hypothesis | Pilot status |
|---|---|
| T2-H1 · Reference and offset operands | Granite passed magnitude and direction retrieval, and Gemma passed direction. This is behavioral evidence for simple operand queries. Reference-date selection did not pass both answer formats on any model. Separate operand circuits have not been demonstrated. |
| T2-H2 · Compositional target computation | Literal relative target preferences were strong. No model survived the balanced-label qualification rule. The factorial recombination and restoration arms have only been verified on fixtures. |
| T2-H3 · Convergence with absolute dates | Unresolved. The absolute-date control separates retrieval competence from the harder relative task. There is no measured absolute–relative content interchange. |
| T2-H4 · Query-dependent construction | Unresolved. The discovery data include source-only observations for the Granite magnitude subtask. These observations cannot localize target formation. |
| T2-H5 · Generic arithmetic | Unresolved. The matched integer controls reveal answer-format sensitivity but establish no internal arithmetic reuse. |
| T2-H6 · Calendar boundary correction | Outside the measured within-month pilot. No boundary crossing was qualified for intervention. |
| T2-H7 · Shortcut explanations | The first exploratory screen had a direction-to-candidate-order shortcut. The revised screen removes that shortcut. The forced-choice gap and differences across absolute, relative, and numeric-control prompts leave answer preparation and format effects as viable explanations. |

## Reproduction

The native model and tokenizer revisions are in the preparation manifest. The corrected execution revision is `854ee173f21298dcfbba03fa7231e83728220f8c`. The discovery jobs were `53449490` (Gemma, 2m23s), `53449405` (SmolLM2, 1m15s) and `53449483` (Granite, 2m33s). Each requested one B200 and four CPU cores. Granite operand localization used the pinned revision `bced072c0676b575d6b2c818d608db7bdde4a443`. The exploratory ordering-biased jobs were `53448859`, `53448858` and `53448911`; the raw outputs remain in the corresponding `t2/screen-<model>-v1` directories below the run root. They are omitted from the corrected behavioral table.

```bash
ROOT=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/deep-temporal-artifacts
CFG=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
"$PY" -m aspd.multimodel.cli.evaluate_deep_temporal prepare --config "$CFG" --output /path/to/new-preparation
"$PY" -m aspd.multimodel.cli.summarize_deep_temporal --prepared "$ROOT/t2/prepared-v3" \
  --screen "$ROOT/t2/screen-balanced-granite-v1" --output /path/to/granite-summary.json
"$PY" -m aspd.multimodel.cli.contrast_deep_temporal --localization "$ROOT/t2/localize-granite-offset-v1" \
  --output /path/to/granite-native-contrasts.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m pytest -q tests/test_deep_temporal.py \
  tests/test_deep_temporal_localization.py tests/test_deep_temporal_reporting.py
```

The pinned launcher `slurm/multimodel/aspd_v31_deep_temporal_screen.sbatch` reproduces each authorized screen on a discovery split with the preparation seal, the frozen code revision, and a fresh output path. GitHub bundles each model's raw scores as `scores.jsonl.gz`. Verify the decompressed bytes against the corresponding `scores.jsonl` SHA-256 in the original run manifest. Discovery inputs and numerical summaries are available in the same bundle. T2’s focused local suite passed 11 tests, with one T1-only case skipped.

The large Granite native tensor remains in the run root at `t2/localize-granite-offset-v1/states.npz`. Its SHA-256 and the exact canonical and native anchor indices are published with the layer summary.
