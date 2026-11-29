# Temporal Mechanism Discovery Phase 2

**ASPD v3.1 · Experiments A–E · Discovery, independent confirmation, and bounded exact intervention**

Phase 2 measured 4,898 prompts and 279,567 aligned anchors across Gemma 2, SmolLM2, and Granite 3.3. It asks whether components first identified around dates participate in reusable computations for contextual routing, representation, intervals, constraints, and structured comparison. The evidence is strongest for behavioral decompositions, replicated context sensitivity, and recurring component dependencies. The observed causal effects remain specific to the tested components, interventions, and prompts.

| Experiment | Strongest result | Evidence state |
| --- | --- | --- |
| A · Context-dependent routing | Three model-specific O/7419 components respond more strongly when an identical expression is introduced as a calendar date. Joint seed removal has a small, context-specific effect on short calendar retrieval in Gemma. | Replicated observational contrast and bounded Gemma intervention effect. Shared selective routing remains unresolved. |
| B · Abstract representation formation | The native representation contrast favoring surface format weakens from date completion to query in all three models. | Replicated observational result. Evidence for representation of date identity across formats remains insufficient. |
| C · Generalized interval representation | The same Gate/4783 → Down/4089 dependency recurs in temporal and price contexts in Gemma and Granite. | Structurally supported in those domains. Endpoint and width interventions do not show consistent positive selectivity. |
| D · Conditional constraint reasoning | Selected rule values are easier to retrieve than to apply in matched competing-calendar prompts. | Behavioral decomposition supported in Gemma and Granite. Contextual rule selection and generalized constraint circuits remain unresolved. |
| E · Hierarchical comparison | Gemma replicates simple magnitude competence. A V → O dependency recurs across D3 and E2, and removing it affects the margin in two of three held-out E2 cases. | Simple comparison is behaviorally supported. Evidence for selective cross-task or hierarchical computation remains insufficient. |

## Phase 1 evidence that motivated the experiments

Phase 1 measured 1,440 prompts, 53,834 aligned anchors, 185 tracked components, 264 Taylor anchors, and 18 exact intervention records. MID:7417 showed a held-out mean shared-activation advantage of 0.381 at marked day–month tokens over general month contexts. It also fired in all 12 date and all 12 inventory examples sharing the same surface expression. Removing the 1117–7417–1529 seed set changed the local output distribution in both roles. Those measurements stopped at the source and did not score later retrieval. In Granite, L17 Gate/4783 → L17 Down/4089 was retained at two matched year and product-ID endpoints, motivating the interval controls.

The original calendar validity task gave Gemma 77/132 correct against 66/132 for a fixed label. None of the three models exceeded the fixed-label baseline on the held-out chronological benchmark. D and E therefore test constituent operations before using exact interventions to interpret the original tasks. All Phase 1 prompts and the previously inspected held-out evidence are exploratory for Phase 2.

## Datasets, splits, and measurements

| Bundle and split | Matched groups | Prompts | Aligned task anchors | Fixed pools | Targeted Taylor anchors |
| --- | ---: | ---: | ---: | ---: | ---: |
| A–C discovery | 54 | 900 | 47,101 | 54 | 498 |
| A–C confirmation | 54 | 900 | 49,134 | 54 | 498 |
| D/E discovery | 168 | 1,550 | 91,315 | 77 | 102 |
| D/E confirmation | 168 | 1,548 | 92,017 | 77 | 102 |
| **Total** | **444** | **4,898** | **279,567** | **262** | **1,200** |

A–C tracks 209 components, including 206 in the representative inventory. D/E tracks 204 components. Anchor counts refer to aligned positions and count each position once across the models. The graph sample is targeted, and D/E graph eligibility depends on the model and operation. The preparation records exact character boundaries, native token IDs, aligned anchor IDs, semantic positions, and matched-group identity. Counterfactuals stay in the same split. Confirmation uses independent prompt families and backgrounds. Measured zeros, inactive components, and unavailable values retain separate states. In A, the identical expression also has identical native source token IDs within each model. The preceding role cues still differ in wording.

All stages use the original three frozen models and ASPD v3.1 step 61,036. Natural BatchTopK uses a dictionary of 8,192 per site, K = 32, and 2,048 aligned anchors per pool. Representative screening uses archived β with K_rep = 3 and τ_rep = 0.07. Taylor parents use K_par = 10 and τ = 0. The same-anchor graph preserves signed E alongside normalized w. A retained edge supports a measured dependency at that anchor under the approved attribution rule. A missing edge can reflect screening or coverage. A path requires the same model and exact anchor throughout.

Exact replay subtracts the joint selected rank-one contributions at one explicit intervention position while retaining clean binary gate support and the original full prompt. One clean forward supplies the baseline for the source, the first later aligned position, and the query. The source and query interventions use separate forwards. Reported later effects include all propagation from the patch. The replay verifies same-anchor parity with the legacy evaluator. The functional diagnostic is **ΔM = clean correct-minus-alternative log-probability margin − ablated margin**, in nats. Positive ΔM means the intervention reduced relative preference for the correct continuation. Output JS measures a different quantity. Matching controls by layer, matrix, archived importance, and activity can leave realized contribution magnitudes or held-out support imbalanced.

## A · Context-dependent information routing

### Same expression, different role

The design contrasts calendar dates, warehouse identifiers, document labels, arbitrary two-field codes, and quantities paired with surnames. Structural controls vary lexical and numerical identities, field order, and whether a number precedes the target. The retrieval conditions separate field, delay, and distractor. In the first matched comparison, the calendar and warehouse instances use the same expression and field question.

On 18 confirmation pairs, MID:7417 shared activation is higher in the calendar context by 0.02117, with a matched-group 95% interval of [0.01836, 0.02372]. MID:1117 changes by −0.00437 and PRE:1529 by +0.01889. O/7419 shows a larger condition separation in normalized component contribution. Those three measurements are model-specific even though the support gate is shared.

| O/7419 component | Mean calendar minus warehouse normalized contribution | 95% matched-group interval |
| --- | ---: | --- |
| Gemma L13 O | +0.143 | [0.125, 0.163] |
| SmolLM2 L9 O | +0.127 | [0.117, 0.137] |
| Granite L20 O | +0.141 | [0.131, 0.153] |

Gemma answers 18/18 short field-2 queries in each role, Granite 17/18 calendar and 16/18 warehouse, and SmolLM2 9/18 in both. The fixed-label baseline is 9/18. With a longer delay and a competing value, Gemma drops to 10/18 in both roles and the other two models score 9/18. These comparisons establish behavioral headroom for the short condition in Gemma and Granite.

### Source intervention and later retrieval

Confirmation job 53278949 uses six frozen matched families, four conditions per family, and all three models. The 6,480 records include the source, first later token, and query readouts, plus separate source and query interventions. The table isolates the **joint 1117–7417–1529 intervention at the source** and reports ΔM measured at the query.

| Model | Short calendar | Short warehouse | Calendar with delay and distractor | Warehouse with delay and distractor |
| --- | ---: | ---: | ---: | ---: |
| Gemma | +0.0625 | −0.0417 | −0.0208 | +0.0417 |
| SmolLM2 | −0.0417 | −0.0313 | +0.0313 | −0.0208 |
| Granite | +0.0208 | −0.0625 | +0.0417 | 0.0000 |

Each cell has six examples. In Gemma's short calendar condition, the joint intervention changes the relative margin by +0.125 nats in three cases, with the other three at numerical zero. Both matched control means are 0.0000 nats. For example, the source `heldout/routing/003/role_calendar` has anchor prefix `cdad5227a9d3` and query anchor prefix `37b604f78203`, with ΔM +0.125 nats. In the short warehouse condition, both controls also average −0.0417 nats. At the query intervention point, the joint candidate and its controls are inactive for every selected case. Those arms provide an inactivity check. The O/7419 intervention also changes direction across conditions and models, despite the replicated contribution contrast. In Gemma its mean ΔM is +0.0208 nats in short calendar and −0.0313 in short warehouse.

The Gemma short-calendar result warrants scrutiny of the exact cases and controls. Its small sample, the role-dependent wording, and the lack of a consistent effect across roles and models leave the precise operation open. The measurements establish a total later response to a source intervention. The attention path responsible for the response remains unidentified.

## B · Abstract representation formation

The format experiment crosses same versus changed calendar date with same versus changed surface format. The same-date, same-format condition uses independent wording. Date-completion anchors, a standardized suffix, and the retrieval query separate comparison points that have each received the full date. Intermediate anchors document the input sequence without treating partially read dates as equivalent. Day, month, and year substitutions probe field identity.

The table summarizes a within-model native representation diagnostic. It subtracts cosine similarity for changed-date, same-format pairs from cosine similarity for same-date, different-format pairs and averages across eight selected native layers. The native measurement is distinct from the normalized ASPD contribution-profile comparison. Zero-norm profile cosines are undefined.

| Model | Completed date | Standard suffix | Query |
| --- | ---: | ---: | ---: |
| Gemma | −0.06104 | −0.01565 | −0.00248 |
| SmolLM2 | −0.04798 | −0.01196 | −0.00309 |
| Granite | −0.04952 | −0.01485 | −0.00681 |

Surface format remains the stronger axis under this contrast at all three stages. The gap narrows after the date, where the prompts also share suffix and query text. Gemma and Granite each answer 17/18 for day-first and ISO retrieval, while SmolLM2 scores 9/18 for both. Successful field retrieval and weaker format contrast are compatible with several internal implementations. There is no qualified format-specific versus common-circuit exact comparison in this phase.

## C · Generalized interval representation

Controlled groups vary domain, interval marker, endpoint order, width, and the relation between the numbers. Temporal and non-temporal conditions can share the same endpoints, and unordered mentions control for the presence of two numbers. Endpoint retrieval and elapsed width use separate questions.

The original Granite L17 Gate/4783 → L17 Down/4089 and the Gemma L16 counterpart recur in 3/3 measured confirmation groups each for temporal and price second endpoints. Their mean w is 0.03831 and 0.04430 in Gemma, and 0.05335 and 0.06226 in Granite, for temporal and price respectively. Product IDs, distance, and abstract numerical second endpoints lack the same retained edge in confirmation despite the discovery observations. SmolLM2 has one observed temporal L8 Up/4783 → Down/4089 edge, with a different upstream matrix identity.

Explicit temporal width scores 3/6 in all models, equal to the fixed label. Numerical width scores 3/6 in Gemma and SmolLM2 and 2/6 in Granite. Boundary-only scores for temporal and numerical questions are 9/12 and 11/12 in Gemma, 6/12 and 6/12 in SmolLM2, and 10/12 and 11/12 in Granite. Thus an intervention readout on width cannot establish the circuit's necessity for a reliably executed behavior in this cohort.

Confirmation job 53278950 replays Gemma and Granite over 12 frozen families per domain. The table takes the joint Gate/4783 and Down/4089 source intervention and reports the later query margin. Each boundary mean uses eight cases and each width mean uses four.

| Model | Temporal boundary | Numerical boundary | Temporal width | Numerical width |
| --- | ---: | ---: | ---: | ---: |
| Gemma | +0.0234 | −0.0313 | −0.0469 | +0.0156 |
| Granite | −0.0156 | −0.0313 | +0.0156 | −0.0313 |

Pooling the two tested domains, joint source means are −0.0078 and −0.0182 nats in Gemma and Granite. The random-matched means are −0.0052 and −0.0182. The nearest learned controls are inactive at all selected sources, and the random-matched controls have at least one active member in only 14/24 source cases per model. The candidate has active members in all 24. All joint query patches and their controls are inactive. These support differences limit the control comparisons. The structural recurrence is strongest in temporal and price contexts. The exact comparison covers temporal and abstract numerical prompts, a separate domain contrast. Selective endpoint retrieval and width computation remain unconfirmed.

## D and E · Behavioral competence before circuit interpretation

The two native scores rank specified answers. The forced format ranks two balanced answer labels. The text format compares the full literal continuation log probabilities without length normalization and is sensitive to tokenization and answer wording. Neither measures free generation. The frozen forced-choice screen requires both labels, at least 20 matched families, at least a ten-percentage-point gain over the discovery-frozen fixed label, and a positive lower bound on a 95% group-bootstrap interval. Text results answer a separate behavioral question. Eligibility for a forced-choice intervention follows the frozen screen for that prompt.

| Operation | Independent confirmation | Interpretation |
| --- | --- | --- |
| D1 · Rule retrieval | Month lengths ranked as text score 70/70 Gemma, 67/70 SmolLM2, and 70/70 Granite. Forced alternatives score 33/70, 33/70, and 34/70. Gemma scores 42/48 on the non-calendar factual-count forced probe versus 24/48 for the fixed label. | The models can discriminate these month facts under the text format. The forced variants expose strong format dependence. |
| D2 · Contextual rule selection | Gemma and Granite retrieve competing calendar limits in 42/48 and 45/48 text-scored cases. Validity judgments under those rules score 26/48 and 24/48 against 24/48. Correct retrieval on both sides of a matched pair is 18/24 and 21/24. Correct validity on both sides is 6/24 and 0/24. | Retrieving the selected value and applying it are behaviorally separable here. Default-rule override remains an open mechanistic hypothesis. |
| D3 · Generalized application | Gemma forced operator accuracy falls from 128/168 in discovery to 103/168 in confirmation versus 84/168 fixed-label. Confirmation gain is +11.3 points, 95% group interval [−7.1, +30.4]. Text accuracy is 135/168. | Forced competence fails the frozen replication screen. The text format is a separate positive diagnostic. |
| E1 · Equality | No simple or structured equality probe passes the frozen forced-choice criterion in both splits. | Insufficient competence for the tested causal prompt format. |
| E2 · Magnitude | Gemma scores 114/120 forced in discovery and 115/120 in confirmation versus 60/120. Confirmation gain interval is [33.3, 59.2] points. Granite scores 77/120 forced in confirmation and 101/120 as text. Gemma also replicates competence on ordered categories. | Gemma's simple forced comparison is a qualified causal target. |
| E3 · Priority selection | Chronological order scores 93/192 Gemma, 96/192 SmolLM2, and 114/192 Granite in confirmation, versus 96/192 for the fixed label. | No model clears the replicated screen. The Granite raw gain is insufficient under the matched-family criterion. |
| E4 · Contextual priority | Competing policy tasks score 22/48, 24/48, and 24/48 forced and 23/48, 25/48, and 25/48 as text in Gemma, SmolLM2, and Granite. | Insufficient competence on the tested competing-policy and fallback formats. |

Under reversed forced-answer order, both magnitude answers are correct in 21/24 Gemma groups, 4/24 SmolLM2 groups, and 6/24 Granite groups. This control exposes answer-format sensitivity that the aggregate rate can hide. The dataset distinguishes ambiguous unspecified February prompts from explicit common- and leap-year questions. The tests separately cover comparison direction, equality at a threshold, and conflicting lower-priority fields. Constraint conjunction remains outside the completed causal scope.

### Cross-task candidate and exact tests

The frozen cross-task screen retained Gemma `L12 V/4312 → L12 O/6608` in D3 and E2. The exact component edge is retained in all three measured source groups per task in each split. There are 12 D3 and nine E2 source records per split. Mean confirmation w is 0.13094 for operators and 0.13651 for magnitude. This is repeated evidence for the same component dependency. Its negative signed Taylor effect does not identify which behavioral operation the pair supports.

| Exact source intervention | Groups | Joint candidate mean ΔM | Nearest learned | Random matched |
| --- | ---: | ---: | ---: | ---: |
| D3 inclusive-lower operator discovery | 3 | +0.1250 | +0.0208 | +0.0833 |
| E2 numerical magnitude discovery | 3 | 0.0000 | 0.0000 | +0.0417 |
| E2 numerical magnitude confirmation | 3 | +0.0625 | −0.0208 | −0.0208 |

E2 confirmation candidate effects are 0, +0.125, and +0.0625 nats. Candidate and controls are active in all three source cases, and the originally preferred answer stays the same under joint removal. The controls share the downstream O component with the candidate and vary the V component, so a control comparison partly isolates the selected V component. At the query the controls are inactive. D3 fails the frozen confirmation competence screen and consequently has no exact confirmation arm. No other model qualified for a matched D3/E2 causal comparison. The result supports structural cross-task reuse in Gemma and limited context-sensitive E2 margin effects. A common selective comparator remains unverified.

The BatchTopK audit fixes the six pilot cases and changes two backgrounds. PRE:4312 and MID:6608 preserve both binary and continuous values in all 24 source comparisons. The audit covers those gates, pools, and anchors.

## Semantic supernodes and cross-model evidence

The temporal catalogs use raw contribution magnitude κ, top eight nonzero anchor supports, and weights normalized within each component's support. The reference concatenates the pooled PRE and MID shared representations before gate projection and BatchTopK. Balanced OT uses cosine dissimilarity. Complete linkage uses the frozen cutoff 0.012002102680746701. Discovery defines the partition. Confirmation checks the fixed clusters without retuning. Covered components require at least ten distinct nonzero confirmation prompts and the catalog mean must reach twenty.

| Catalog | Covered components | Clusters | Singletons | Multicomponent clusters within the frozen cutoff on confirmation |
| --- | ---: | ---: | ---: | ---: |
| A–C | 188 of 197 assessed | 85 | 54 | 11/31 |
| D/E | 186 | 78 | 49 | 11/29 |

Mean nonzero confirmation coverage is 725 prompt contexts per retained A–C component and about 1,208 per retained D/E component. These are component-level counts and do not estimate independent circuit recurrence. The largest A–C cluster has 29 components, and all 232 discovery support incidences fall on the shared `Answer:` scaffold. That is concrete evidence that prompt format can dominate semantic grouping. The natural-text catalog remains separate. Shared-support identity, distribution similarity, same-anchor dependency, and selective effect provide distinct levels of evidence. Phase 2 finds cross-model observational and structural correspondences. It does not establish cross-model causal equivalence.

The exact source interventions also provide cross-model comparisons at the aligned query. For A's joint seed removal, mean total variation between the normalized downstream gate effect distributions is 0.772 for Gemma–Granite, 0.825 for Gemma–SmolLM2, and 0.677 for Granite–SmolLM2. Each average uses 24 matched query anchors with both distributions defined. Mean output JS in Gemma, SmolLM2, and Granite is 0.000163, 0.000550, and 0.000369 nats respectively. The normalized distributions can differ substantially even with small output changes. For C's joint interval intervention, Gemma has zero measured total for the screened downstream gate effects at all 24 query anchors, so all 24 Gemma–Granite total variation values are undefined. Output JS remains defined, with means of 0.000138 and 0.000425 nats. The E2 confirmation replay covers Gemma only.

## Reproducibility and resource record

### Checkpoint and execution source

Checkpoint manifest SHA-256 for step 61,036 is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`.

| Model | Frozen model and tokenizer revision |
| --- | --- |
| `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` |
| `ibm-granite/granite-3.3-2b-instruct` | `707f574c62054322f6b5b04b6d075f0a8f05e0f0` |

The Phase 2 measurement worktree is based on `0be2b8130ffb89b364c2f39de3e679a3f54aa52e` and the replay worktree on `b8228fc9f4146f4675f55d5c79e6de24da2b578e`. The sealed preparation records working-tree changes. A clean checkout of either base revision alone does not reproduce the runs. Use the retained worktrees and verify each run's manifest and source hashes. This report commit publishes documentation. The experiment code and raw artifacts remain in their versioned research workspaces.

| Dataset configuration under `configs/multimodel/aspd_v3/` | SHA-256 |
| --- | --- |
| `temporal_mechanism_phase2_v1.yaml` | `e61db1bc8ec62439c3c32db6753d8bc7c3f60c8774e29ffb53fae99bac3d2393` |
| `temporal_conditional_computation_v1.yaml` | `9e90f1cda11824b458e41c300f522a440f3696b0c2952f95716bcf9c2ee364f4` |

### Run sequence

Set `CONFIG` to the relevant configuration and `RUN` to a fresh output prefix. Run the shared phases from the retained measurement worktree. For D/E, run the native discovery scorer and freeze its competence screen before calibrating ASPD. Pass `--behavior-screen "$RUN-behavior-lock.json"` on all D/E ASPD runs and use four calibration pools. A–C uses one calibration pool.

```bash
python -m aspd.multimodel.cli.prepare_temporal --config "$CONFIG" --output "$RUN-prepared"
# D/E only
python -m aspd.multimodel.cli.measure_temporal_conditional_behavior --config "$CONFIG" \
  --prepared "$RUN-prepared" --split discovery --output "$RUN-behavior-discovery"
python -m aspd.multimodel.cli.lock_temporal_conditional_screen --config "$CONFIG" \
  --prepared "$RUN-prepared" --behavior "$RUN-behavior-discovery" --output "$RUN-behavior-lock.json"
# Common sequence shown for A–C
python -m aspd.multimodel.cli.evaluate_temporal --config "$CONFIG" --prepared "$RUN-prepared" \
  --split discovery --limit 1 --output "$RUN-benchmark"
python -m aspd.multimodel.cli.evaluate_temporal --config "$CONFIG" --prepared "$RUN-prepared" \
  --split discovery --cohort "$RUN-benchmark" --output "$RUN-discovery"
python -m aspd.multimodel.cli.freeze_temporal_phase2 --config "$CONFIG" --prepared "$RUN-prepared" \
  --discovery "$RUN-discovery" --output "$RUN-frozen.json"
python -m aspd.multimodel.cli.evaluate_temporal --config "$CONFIG" --prepared "$RUN-prepared" \
  --split heldout --cohort "$RUN-discovery" --frozen-targets "$RUN-frozen.json" --output "$RUN-confirmation"
```

For held-out D/E native scores, use `--split heldout --discovery "$RUN-behavior-discovery"`. The reuse audit reads the original behavioral screen and reruns confirmation with the frozen discovery nomination. `prepare_temporal_phase2_exact` and `prepare_temporal_conditional_exact` prepare the exact handoffs from sealed inputs. The retained `slurm/multimodel/aspd_v3_temporal_phase2_exact.sbatch` checks replay source hashes. Formatting diagnostics come from `measure_temporal_phase2_native`. The Temporal exporter is `export_temporal_workbench`, and statistics and witness joins are performed by the Phase 2 summary and conditional reuse tools.

### Run and artifact map

Raw outputs live below the repository's `.codex_runtime/` directory using prefixes `temporal-mechanism-phase2-v1-` and `temporal-conditional-computation-v1-`. Distributions, exact anchor IDs, coefficients, and Taylor witnesses are in the respective discovery and confirmation bundles. The interval and routing confirmation results here use the completed exact runs, superseding the interim A–C report.

| Run | Slurm job | Wall time | Peak and storage |
| --- | ---: | ---: | --- |
| A–C discovery | 53275359 | 18:33 | 56.7 GiB GPU reserved, 5.8 GiB RSS, 151 MiB |
| A–C confirmation | 53277240 | 21:54 | 56.7 GiB GPU reserved, 5.8 GiB RSS, 165 MiB |
| A–C native format replay | 53279158 / 53279278 | 1:34 / 1:30 | Separate discovery and confirmation artifacts |
| A routing exact confirmation | 53278949 | 8:28 | 19.3 GiB peak GPU recorded, 6.7 GiB RSS, 140.69 MiB, 6,480 readout records |
| C interval exact confirmation | 53278950 | 4:40 | 19.3 GiB peak GPU recorded, 6.4 GiB RSS, 41.92 MiB, 2,592 readout records |
| D/E native | 53291970 / 53294935 | 1:36 / 1:36 | Full prompt scoring in each split |
| D/E ASPD discovery | 53293080 | 11:58 | 56.9 GiB GPU reserved, 5.9 GiB RSS, 253 MiB |
| D/E ASPD confirmation | 53294936 | 22:58 | 57.1 GiB GPU reserved, 5.9 GiB RSS, 268 MiB |
| D/E exact discovery / E2 exact confirmation | 53294921 / 53296005 | 1:52 / 1:49 | 72 / 36 readout records |
| D/E BatchTopK sensitivity | 53295074 | 4:25 | 24 source support comparisons |
| D/E Workbench export | 53296411 | 3:26 | CPU packaging, 160 MiB |

Reported wall times are Slurm execution times. Extraction peaks use allocator-reserved GPU memory, while replay peaks use each replay's recorded GPU field. Readout counts include repeated cases under different components, intervention conditions, and coordinates. None is an independent sample count. The A–C exact discovery pilots are jobs 53275368 and 53277844. The discovery candidate freezes are jobs 53277236 and 53293116. The D/E completed compute runs together used approximately 50 B200 minutes.

| Sealed file | SHA-256 |
| --- | --- |
| A routing exact confirmation `results.json` | `3f5ec9e5f1505afeffdd712f9e505ae6b2bbf40c14b8abbf66aeb050c9fb977f` |
| C interval exact confirmation `results.json` | `2bbd9284c00eefd16fc098afad461fcc68c911f9e734a64f592c82bba7d24831` |
| D/E exact discovery `results.json` | `7e17b3b023776364ee72ce4afad0508ff923f13c643b7d56dca42920ba13fafe` |
| E2 exact confirmation `results.json` | `cfc07f06101472be1f2ddde239f446a4fdf7de171cfe3c7e613c1d3dc8a8ad7d` |
| A–C Workbench index | `dd71486f7dbf675e4d743bdbc5845c9f16ba547e9a3b428882d63770e8b00c2f` |
| D/E Workbench index | `334ccc4de50018cd82e5e0bd76c26523de6a9024801be5f84435a3b4bf03bbe7` |

The D/E Workbench release includes discovery and confirmation, both scoring formats, matched graph witnesses, and the exact E2 evidence. Its release checks recorded 17 targeted Python tests, 87 frontend unit tests, TypeScript, a production build, and Chromium validation of those views and existing Temporal views. The A–C Workbench index predates the later A/C exact-confirmation results summarized here. Those results are available in the sealed replay archives. This documentation release does not publish a new frontend bundle.

## Interpretation boundaries

- In A, the calendar role is established in the prefix, but lexical cues and semantic role still covary. Identical source tokens control the surface expression. Matched paraphrases and comparable active, norm-matched controls would distinguish role sensitivity from response to particular cues.
- In B, narrowing format separation at the common query can reflect shared wording. Evidence for abstraction would require retained date identity and selective effects across formats and fields.
- In C, the graph recurs in two domains while the numerical and duration causal probes have limited competence or control support. The measured evidence leaves interval-marker processing, endpoint retrieval, and width computation separable.
- In D/E, the native scoring-format differences are large enough to change which hypotheses qualify for causal tests. The E2 intervention effect covers three independently frozen cases and the D3 counterpart has no eligible confirmation intervention. Contextual rule selection, conditional fallback, and cross-task functional equivalence remain unresolved.
- Temporal prompt scaffolding accounts for some of the largest OT groups. Same-anchor structural recurrence, semantic clustering, and source-to-query intervention effects require separate evaluation before making a claim about a shared mechanism.
