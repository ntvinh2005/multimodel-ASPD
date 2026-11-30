# Experiment B · What prepares a transferable month signal?

## Executive summary

Gemma has two verified local ways of strengthening a late-month-biased write. The Up contribution functions in both written and numerical date formats. The Gate contribution responds to written date-like structure and has a smaller advantage over an active learned alternative. The written path through L19 MLP explains part of the late attention message. The tested feature fails the prespecified individual month-identity comparison.

Granite provides the strongest role of a native source MLP. An ISO-derived month change still reaches a written recipient after removal of the tested code and day directions. Restoring the clean L32 MLP write reduces this effect in the late message and in the receiving MLP, with paired advantages over matched controls. The reverse direction has different control behavior, and SmolLM2's native preparation remains exploratory. These are bounded circuit fragments with separate scientific scopes.

## Scope and status

The prior fixed-routing interventions identify a native retrieval route in each model. Gemma L22 H1, SmolLM2 L21 H2 and Granite L33 H27 send month information to the query, where the native MLP responds. Granite supports bidirectional source interchange at the final month token after L32. SmolLM2 supports one direction into ISO after L16. The Gemma L14 Down/MID:27 removal changes a small, reproducible part of the late message in both formats under the earlier source corridor. These results define the starting points for the new study. [Pinned prior Experiment B report](https://github.com/ntvinh2005/multimodel-ASPD/blob/44f043f88a4eefff9145e8c7a98efe20a614a8c3/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md)

The initial targeted GPU run tests Gemma. The existing Granite and SmolLM2 source, value, query and control captures are available for later targeted analysis. Native layer and ASPD component identities refer to the frozen model revisions at checkpoint step 61,036. The intervention study keeps the original binary BatchTopK support and obtains it jointly from all three models.

## Gemma hypotheses and missing tests

At one earlier held-out June anchor, the rank-one L14 Up/MID:27 and L14 Gate/MID:7417 writes were measured as Taylor parents of L14 Down/MID:27, with normalized weights 0.0462 and 0.0422. The prior study tested removal of the Down write and restoration of the late L22 V value. The remaining tests perturb the Gate/Up contributions for that specific L14 Down receiver, interchange the Down coefficient between matched months, and restore a native write between L15 and L21.

The local replay changes only the candidate Gate or Up message going into the gated product read by Down/27 at the native month-end position. It retains every other contribution at its captured value. The Down gate is fixed and the native gated multiplication runs again. Separate arms remove Gate, Up, and both. Same-branch learned controls must be active and are scaled to the target removal norm. Seeded random writes match the same norm. Source and receiver support are recorded for every case.

The end-to-end source corridor changes only the rank-one Down/27 write at the final source token, clamping residual states outside the exact native source span at each block. Native attention, residual additions, normalization and MLPs inside the span remain live. The late message uses the clean recipient's routing weights and selected query receiver. We record the signed change relative to the clean within-format month difference in both the late message and receiving MLP. Native-attention or native-MLP restoration replaces only the chosen operation's write at the final source token with its clean value while preserving the earlier intervention. This is a mediation test at a native-operation boundary. The source-to-receiver directional effect follows the declared corridor, and the individual internal ASPD connections remain to be localized.

Month-change coefficient shifts compete against the same-month paraphrase and field shifts, changed product identifiers and changed day digits. Coefficient interchanges require active support in the receiver and both donors. A secondary readout measures Gemma L15 Down/MID:7417 along the same B corridor when its gate is active. It tests a distinct candidate under a common anchor. The historical A circuit and B measurements come from separate examples.

The split contains 8 discovery families and 24 fresh confirmation families, with different families and wording between splits. Each family changes month independently of day and year. Both source formats, written and numerical query answers, and verbal March examples are recorded, with the primary causal replay confined to the written-answer date recipients. Values and formatting controls are separate conditions. The finalized tests will use family-level comparison, report the joint-support population separately, check identity error and backend discrepancy, and preserve every control arm. The exploratory scan nominates at most one native attention and one native MLP restoration site by their median change divided by the preceding residual change on discovery.

The joint encoder loads the sealed natural background portion of Experiment C's cached 2,048-anchor validation pools. Discovery and held-out task anchors are newly encoded with the original natural pool merge and gate-selection contract.

## Reproduce the Gemma pilot

The clone is based on prior B commit `44f043f88a4eefff9145e8c7a98efe20a614a8c3`. The exact CLI is `aspd.multimodel.cli.trace_month_component`. Use the pinned project Python environment and offline model cache. Prepare both splits with seed 918347. Run discovery with the provided Slurm wrapper after verifying the task and background seals. The holdout requires the sealed discovery nomination.

```bash
CONFIG=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
python -m aspd.multimodel.cli.trace_month_component prepare \
  --config "$CONFIG" --output ../experiment-b-month-component-v1-prepared
python -m aspd.multimodel.cli.trace_month_component run \
  --config "$CONFIG" --prepared ../experiment-b-month-component-v1-prepared \
  --background ../experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools \
  --split discovery --output ../experiment-b-month-component-v1-discovery
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m pytest -q \
  tests/test_temporal_month_corridor.py tests/test_temporal_internal_edges.py \
  tests/test_temporal_attention_edges.py
```

## Archive reanalysis

The previous sealed 24-family Gemma observation archive supplies a result that narrows the Gate/7417 hypothesis before the new GPU work. At the final month token, MID:7417 is active in 48/48 day-first dates and 48/48 day-first prompts with different day and year. It is inactive in 48/48 ISO dates and 48/48 written product labels. This gate can condition a day-first branch in those examples. The earlier ISO Down/27 effect must arrive without that Gate/7417 rank-one write under the frozen support. Instrumenting Gemma L15 Down/MID:7417 separately keeps this result compatible with the A hypothesis about processing a written number–month expression.

MID:27 has support in 23/48 day-first dates and 26/48 written product labels. In ISO it has support in 18/48 dates and zero support in 48 numeric product-code and 48 day-number cases each. The local token IDs are preserved by these controls. The native token positions differ, so the ISO result establishes context dependence in this corpus and leaves position and field parsing unresolved. Neither activation comparison identifies the payload of the write. [Prior confirmation component records](https://github.com/ntvinh2005/multimodel-ASPD/tree/44f043f88a4eefff9145e8c7a98efe20a614a8c3/docs/multimodel/results/aspd_v3_1_temporal_experiment_b_assets/convergence)

The archive analysis also measures how the source geometry changes after removing within-pair numerical day and product-label directions. For each family and each format, least squares removes the recorded directions in the model's own vector space. Day-first has one lexical control. ISO has numeric code and day controls. The archived states and native source anchors are joined through their sealed preparation records. These are descriptive post-hoc projections and preserve the earlier causal evidence.

| Prior site | Raw cross-format month-change cosine | Cosine after removing tested control directions |
|---|---:|---:|
| Granite L32, final source | 0.706 | 0.309 |
| Granite L33 H27, isolated message | 0.933 | 0.144 |
| SmolLM2 L16, final source | 0.664 | 0.244 |
| SmolLM2 L21 H2, isolated message | 0.782 | 0.147 |

The larger original cosine contains a substantial part aligned with the matched day/code direction. The residualized directions keep some alignment. Removing that subspace changes the vectors and leaves the relative contributions of lexical and calendar evidence to natural retrieval unresolved. Because native residual states may contain both, the next intervention changes the source before the candidate block, restores the block's clean attention and MLP writes separately, and tests a norm-matched donor with those control directions removed. The primary receiver is the already-localized native message and the receiving MLP. The source restoration sites are frozen from the prior findings. For SmolLM2, edit after L15 and restore at L16 across the month span. For Granite, edit after L31 and restore at L32 at the final month token. The results will test native-operation mediation under the declared boundary.

## Stronger batching preflight

Tokenizing the real discovery prompts revealed 498–538 aligned anchors per independent group. The draft 512 task cap would have rejected five intact groups before any model load. The corrected preparation uses the frozen existing 1,536 task-anchor budget and verifies both split partitions at preparation and runtime. The total pool remains exactly 2,048 anchors. The prompt IDs, corpus content and native token positions remain identical to the earlier prepared task payload. C's natural validation pool files are used independently of its experimental task prompts. The split ranges remain separate.

The native archive release includes [family-level intervals and source checksums](aspd_v31_experiment_b_month_mechanism_assets/archive-audit/summary.json). Its archived 24-family confirmation was already examined by the previous study. The projection is a secondary archive analysis. The new restoration hypothesis uses a separate preregistered holdout.

## Frozen confirmation gate

The corrected discovery uses four intact natural pools with 1,018, 1,054, 1,513 and 518 task anchors respectively. Every pool has exactly 2,048 anchors once the cached natural background is added. The 24 independent holdout families occupy twelve pools, none shared with discovery. Both corpora preserve their original file hashes after the preflight correction.

The preliminary global-β control screen has limited coverage. In the historical B support archive, the top 24 same-matrix coefficients by mean component size offer only two eligible Gate cases and zero Up cases. β-qualified components beyond that shortlist coactivate much more often. Gemma L14 Gate/MID:774, Gate/MID:1117 and Gate/MID:2279 each coactivate on all 23 historical day-first dates with both candidate gates active. Gemma L14 Up/MID:5223 and Up/MID:1657 each coactivate on all 18 historical active ISO months. These counts nominate learned competitors. The new study freezes these choices using live discovery support.

The final control plan uses the sealed discovery responses. Within the same matrix, eligible β above 0.07 is ranked first by independent joint-support families, then by cases, then by closeness to the target's archived β. The matched learned edit has the target rank-one message norm in every active case. The analysis requires three eligible discovery families to nominate a control, at least twelve eligible holdout families per claimed contrast, and paired 95% intervals above zero for the target advantage. The corridor comparison also requires 90% of paired cases to resolve above ten times the same-case message floor. Those criteria apply independently to each direction. Sparse support takes precedence over apparent large single-case effects.

```bash
python -m aspd.multimodel.cli.freeze_month_component_controls \
  --config "$CONFIG" --discovery ../experiment-b-month-component-v1-discovery-packed \
  --output ../experiment-b-month-component-v1-frozen-controls
python -m aspd.multimodel.cli.trace_month_component run \
  --config "$CONFIG" --prepared ../experiment-b-month-component-v1-prepared-packed \
  --background ../experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools \
  --split heldout --plan ../experiment-b-month-component-v1-frozen-controls \
  --output ../experiment-b-month-component-v1-confirmation-packed
```

## Gemma path under test

```mermaid
flowchart LR
  G["L14 Gate/MID:7417<br/>June at native token 11"] -->|"Prior day-first Taylor w 0.0422"| D["L14 Down/MID:27<br/>same anchor"]
  U["L14 Up/MID:27<br/>same anchor"] -->|"Prior Taylor w 0.0462"| D
  D -->|"Prior clamped rank-one removal"| R["L15–L21 native source corridor<br/>intermediate operation unresolved"]
  R --> V["L22 native V"]
  V -->|"Prior clean V restoration cancels downstream response"| H["L22 H1 → O at query token 28"]
  H -->|"Prior fixed-routing receiver replay"| M["L22 native MLP"]
```

This archived June witness has prompt ID `heldout/00/date/day_first/6` and source anchor `f3cb173f00621d4e4cb545248ccdebc2c11716c1777f22458815fb87309367e3`. The numerical Gate and Up weights are same-anchor local Taylor measurements at that anchor. Their targeted exact local tests are the initial new Gemma stage. The L15 Down/MID:7417 exploratory corridor response has independent evidence status. The fact that its numerical gate ID matches the L14 Gate input doesn't establish that they perform the same operation.

## Late-year support shifts the functional test

Archived MID:27 activation is concentrated in late-year months. September through December give 16/16 active date prompts in both formats. August gives 4/4 in day-first and 2/4 in ISO. January through July give 3/28 in day-first and 0/28 in ISO. The four strongest retained natural MID:27 snippets covered October and November in the separate natural validation extraction. The archived controlled runs and the independent natural snippets support a narrower category hypothesis. They also leave room for a flexible learned template covering those dates.

The archived B donor pair has both months naturally active in only one day-first family and no ISO family. Removing a late-year component could therefore move a late-month readout toward an early foil without distinguishing two late identities. The balanced fresh pilot is still useful for local Gate and Up edge checks and the support pattern. Its 24 held-out families remain reserved. The more diagnostic cohort holds MID:27 support fixed where observed and compares all six September–December pairs. A separate early-month condition tests the support boundary. Each family also inserts the identical written or numerical expression into a code-labeled context at the same tested native token indices. The preparation checks identical native month-span token IDs and indices independently in all three models.

The active-cohort seed is 918348. There are eight new discovery families and 24 disjoint confirmation families. Its case IDs and natural background pools differ from the balanced cohort. The original numerical-day, short code, paraphrase and changed-day/year controls remain. The initial experiment asks whether the active Down coefficient influences the particular late-year donor's message, or whether switching the visible context or removing the same component explains its effect. A rank-one component can modulate a fixed write direction. Multiple output interpretations may still depend on the recipient state or on additional components.

```bash
python -m aspd.multimodel.cli.trace_month_component prepare \
  --cohort active --config "$CONFIG" --output ../experiment-b-month-component-v2-active-prepared
```

The targeted native B pilot uses a single Slurm allocation for SmolLM2 and Granite, with separate sequential processes and output seals. It changes the upstream state before the nominated operation and preserves the already-established recipient Q/K routing when carrying the late measured V difference to the query. The existing direct receiver evaluation establishes content transport. This new source restoration asks which preceding native operation contributes to that content under the declared boundary.

## Balanced pilot results

The balanced discovery job 53443496 evaluated 178 source profiles, 113 receiver-local MLP records and 32 clamped-corridor date records. The run took 247.45 seconds and used 63.09 GiB of peak PyTorch reserved GPU memory. Checkpoint loading is included. Identical-arm replay produced zero message and receiver drift. The independent single-versus-batched V discrepancy was at most 4.11e-6 in day-first and 1.06e-5 in ISO. All 6 and 5 active date removals, respectively, cleared ten times the corresponding message norm floor.

At the marked month end, MID:27 fired on 6/6 August–December day-first dates, 5/6 corresponding ISO dates, and 0/10 earlier dates in either format. Zero families had both date donors active, leaving the Month/27 donor scalar comparison undefined in this cohort. Removing its clean Down write shifted the late message toward the foil by +0.0605 in day-first and +0.0837 in ISO, compared with +0.0153 and +0.0297 for norm-matched same-matrix learned writes. The foil lay outside the naturally supported donor set. This makes category or gain modulation a viable account.

| Receiver-local removal, patched minus clean | Families | Mean signed normalized Down effect | Mean norm-control magnitude |
|---|---:|---:|---:|
| Gemma L14 Gate/MID:7417, day-first | 6 | +0.1261 | 0.0184 |
| Gemma L14 Up/MID:27, day-first | 6 | +0.3386 | 0.0126 |
| Gemma L14 Up/MID:27, ISO | 5 | +0.3613 | 0.0174 |
| Gemma L14 Gate/MID:7417, ISO | 0 | unavailable | unavailable |

The sign is the change in gated receiving coefficient multiplied by the write norm and divided by the archived output scale. It is the opposite subtraction convention to a clean-minus-intervened Taylor estimate. These same-anchor replay effects verify that replacing the indicated input contribution can affect the native local Down computation on the tested active discovery cases. The feature-selective interpretation requires an active learned control. The preliminary learned peers were inactive for these local rows. The active-cohort run expands the peer search using naturally coactive cases and calibrates the matched removal norm per case.

The corridor nominates L15 attention and L19 MLP as the strongest relative propagation sites in their operation classes. Both are carried forward as restoration targets. A passive probe of the A candidate L15 Down/MID:7417 at the same B month token showed a mean +0.02656 coefficient response to L14 Down/27 removal in six coactive day-first families. This measured response is total under the source corridor and could reach the readout through several live computations. It neither tests a direct ASPD edge nor places the two previously measured circuits on one anchor.

In the next run, live and restored source replays use equal padded batch shapes. Candidate-donor and Down-removal interventions each receive a separate norm-matched learned and random control. Cross-format donor effects are available in both their natural scale and a version matched to the within-format edit norm.

## Native pilot recovery

Initial serial native job 53444637 ended after 19 seconds on SmolLM2 at the independent clean V parity check. The failure preceded Granite model loading and artifact sealing. The live trial had one row per donor control, while the restoration trial used a two-row batch. These different kernel shapes can produce different FP32 clean outputs despite identical weights, tokens and baseline interventions. The earlier sealed native corpus already recorded eager single-versus-batched clean V differences. The recovery uses identical padded batch shapes for live and restoration passes and retains the 1e-5 clean tolerance. A zero-edit row and each restoration's clean row remain independent checks.

In the balanced cases Gate/MID:7417 fired on every written-date month token, including the ten early-year cases where MID:27 was off. The coactive Down/27 write was negative in its fixed factor gauge, with mean signed normalized coefficient −0.3705 in the written cases and −0.7674 in ISO. Removing Gate or Up moved the coactive Down readout toward zero. These local signals suggest a written-date branch can strengthen a rank-one contribution whose activation favors late-year months. The Up input participates in both tested formats. The joint minus the sum of the two single removals ranged from −0.2122 to −0.0446 on the normalized coefficient axis across six written pairs. Native gated multiplication accounts for basic nonadditivity. Evidence of late-year category sensitivity and evidence of individual month identity remain separate.

The balanced run's [raw sealed discovery records](aspd_v31_experiment_b_month_mechanism_assets/balanced-discovery/manifest.json) and [family-level summary](aspd_v31_experiment_b_month_mechanism_assets/balanced-discovery-summary/summary.json) retain the ranks, native positions, support, source and query anchors, and per-arm values.

## Decision rule for within-active identity

The primary test requires natural activity in the recipient, donor, and donor reference for the exact same component identity. The effect must point toward the donor month on both the fixed-routing L22 H1 value message and the native receiving MLP. The paired-family 95% lower bound must be positive in each readout and for the relevant active same-matrix norm-matched, random norm-matched, same-month wording/field and same-surface context comparisons. The minimum is twelve independent paired families per required contrast. At least 90% of candidate message effects must exceed ten times their measured numerical floor. Inactive controls retain their natural support observations and leave the causal comparison unavailable. A cross-format mechanism additionally requires both recipient formats and the matched-norm cross-format comparison to meet the criteria. Signed effect is patched minus clean in the recipient's frozen component or natural readout direction.

Only the 24 within-active families are eligible for a renewed Gemma confirmation. Those inputs are disjoint from prior archives and both discovery cohorts. Each claim remains conditional on its own support, norms, and stability. The earlier balanced holdout remains reserved. Should the donor manipulation fail to qualify on discovery, the remaining positive local interaction and measured native mediation can be reported without promoting identity transfer. The native SmolLM2 and Granite confirmation decision is separate and uses the predeclared scoped preparation path.

## Within-active discovery

Slurm job 53445259 completed all 224 profiles, 160 local records and 32 date-corridor replays in 198.67 seconds inside the runner. Peak PyTorch reserved memory was about 60.95 GiB. The output seals are available with the [per-case records](aspd_v31_experiment_b_month_mechanism_assets/active-discovery/manifest.json) and [paired intervals](aspd_v31_experiment_b_month_mechanism_assets/active-discovery-summary/summary.json).

All 16 marked late-month dates in each format activate MID:27. All 16 exact-surface, exact-native-position code contexts also activate it, including ISO. Bare ISO product codes and tagged ISO day numbers give 0/16 each. Early-month conditions give 2/8 in day-first and 0/8 in ISO. MID:7417 fires in all 16 day-first dates, all 16 same-surface code contexts, and all eight early-month date controls, It has 0/16 support on standalone written labels and on ISO dates. These controls support a written-date-like structure response for the Gate branch and a late-month/token pattern for the Up-to-Down branch. The tested arbitrary code context preserves the visible date-like structure and leaves support intact. Bare numerical token identity is insufficient in ISO.

The positive donor effects fell short of the frozen identity rule. Within-active donor edits averaged +0.02530 in the late written-format message and +0.02383 in ISO. The corresponding receiving MLP directional fractions were +0.00127 and +0.00271. Written receiving MLP advantage over the norm-matched random control was +0.000526 [−0.000291, +0.001359]. ISO message advantage over the active learned control was +0.002119 [−0.003971, +0.008097]. Its MLP advantage also failed the paired rule. The raw cross-format donor scalars often differ in size. Equal-norm cross-format and same-format interventions converge when both scalar changes share sign, because the same physical rank-one write direction is used. The intervention equates the two write vectors whenever the scalar signs match.

| Exact local discovery edge | Signed normalized receiver response [95% CI] | Advantage over active norm-matched learned peer [95% CI] |
|---|---:|---:|
| Gemma L14 Gate/MID:7417 → L14 Down/MID:27, day-first | +0.1680 [0.1521, 0.1825] | +0.01967 [0.01007, 0.02797] |
| Gemma L14 Up/MID:27 → L14 Down/MID:27, day-first | +0.4112 [0.3353, 0.4865] | +0.4080 [0.3329, 0.4825] |
| Gemma L14 Up/MID:27 → L14 Down/MID:27, ISO | +0.5118 [0.4663, 0.5625] | +0.5102 [0.4647, 0.5608] |

Each row uses eight independent families and 16 jointly active prompts. The Gate is inactive in ISO. Removal produces a positive change in the Down coefficient. Natural coefficients are negative in the observed gauge. The L14 Gate learned peer is L14 Gate/MID:1117, which also has a large local effect. The learned Up peer is L14 Up/MID:685 in both formats. The target advantage over seeded random norm controls is positive in all three local rows. These are exactly controlled local dependencies on discovery examples. They leave whether the component function is unique against a broader matched population open.

Restoring the native L19 MLP write during Down/27 removal reduces the day-first donor-oriented message by +0.008116 [0.004760, 0.012374] and the receiving MLP by +0.000806 [0.000517, 0.001090]. ISO L19 attenuation fails the joint readout criterion, and L15 attention restoration increases the response in both formats. The L19 native mediation remains unqualified against restoration controls in the discovery pilot. The A L15 Down/MID:7417 readout changes by mean +0.03856 under the written Down/27 corridor intervention. This passive readout remains a total consequence of the B boundary.

## Scope of the fresh causal confirmation

The scoped holdout uses the 24 untouched independent late-month families. It tests the three exact local rows above and preserves the L19 MLP restoration at the written source token as a secondary path test. The earlier individual identity and L15 results remain discovery evidence. The L19 test restores the same native operator under three separate source interventions. These are Down/27 removal, a same-matrix learned removal matched to the Down write norm, and a seeded random write of the same norm. The signed target attenuation is compared pairwise with both equally strong control attenuations, in the same recipient message and MLP readouts. Each local or path claim uses at least twelve jointly active paired families, positive pointwise 95% lower bounds for its predeclared signed effect and paired control advantages, and the established numerical checks.

```bash
python -m aspd.multimodel.cli.freeze_month_component_controls \
  --config "$CONFIG" --discovery ../experiment-b-month-component-v2-active-discovery \
  --scope local-written-restoration --output ../experiment-b-month-component-v2-local-frozen
python -m aspd.multimodel.cli.trace_month_component run \
  --config "$CONFIG" --prepared ../experiment-b-month-component-v2-active-prepared \
  --background ../experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools \
  --split heldout --scope local-written-restoration \
  --plan ../experiment-b-month-component-v2-local-frozen \
  --output ../experiment-b-month-component-v2-local-confirmation
```

## Native source preparation in SmolLM2 and Granite

Job 53445891 completed the equal-shape replay on eight independent families per model. It used 32.09 runner seconds and 8.13 GiB peak PyTorch reserved GPU memory for SmolLM2, and 38.27 seconds and 12.48 GiB for Granite. Both used the same B200 sequentially. Same-batch identity errors were zero in both models. Single-sequence versus live-batch clean V discrepancies reached 2.87e-5 in SmolLM2 and 6.68e-5 in Granite. The per-case message floors preserve this backend uncertainty. [Native measurements and intervals](aspd_v31_experiment_b_month_mechanism_assets/native-discovery/paired-summary/summary.json)

| Model and source operation restored | Day-first message / query MLP attenuation | ISO message / query MLP attenuation |
|---|---:|---:|
| SmolLM2 L16 native MLP | +0.195 / +0.101 | +0.349 / +0.125 |
| Granite L32 native MLP | +0.245 / +0.149 | +0.267 / +0.141 |

Each cell is the loss of signed donor-aligned response after restoring the selected source MLP write to its clean value while retaining the earlier state edit. All four effects on the L21 or L33 message and their corresponding MLP effects have pointwise paired 95% intervals above zero. The numbers are directional fractions in separate native model coordinates. Earlier source attention output restoration changes little in SmolLM2. In Granite it slightly increases the written response and barely attenuates the ISO response. These controlled native interventions identify an MLP-mediated part of the source computation under this boundary. They leave a residual route and other source operations available.

For Granite, projecting out the observed ISO day-number and product-code directions before an equal-norm source edit retains a specific advantage in the written recipient. The paired advantages over the equal-norm code edit are +0.506 [0.432, 0.595] in the L33 H27 message and +0.406 [0.296, 0.523] in the query MLP. The reverse direction favors the equal-norm code comparison, with projected-content differences −0.287 and −0.216. In SmolLM2, the code comparison also exceeds the projected-content control in both directions. Thus the stronger Granite observation is constrained to one direction, and effects on natural native date retrieval can depend on lexical or numeric source directions even when a native MLP mediates them.

```mermaid
flowchart LR
  S["SmolLM2 L15 source span<br/>January at token 7 or 01 at 10–11"] --> M["L16 native MLP write"]
  M -->|"Clean write restored<br/>message attenuation .195 / .349"| V["L21 native V → H2"]
  V -->|"Clean recipient Q/K routing"| Q["L21 O and MLP at query 21 or 23"]
```

```mermaid
flowchart LR
  S["Granite L31 final source token<br/>January at 7 or 01 at 11"] --> M["L32 native MLP write"]
  M -->|"Clean write restored<br/>message attenuation .245 / .267"| V["L33 native V → H27"]
  V -->|"Clean recipient Q/K routing"| Q["L33 O and MLP at query 21 or 23"]
```

Diagrams use zero-based positions from the first January/June discovery family. Numerical edge labels are the averages from the study, first day-first and then ISO. These operations lie beyond the relevant ASPD coverage. They are native operation and message evidence with individually measured token positions. The ASPD and cross-model correspondence at those sites remains unresolved.

The new Granite-only holdout tests the frozen written-recipient direction on 24 previously unevaluated balanced native families. It restores L32 MLP under the projected content contrast, the equal-norm learned code comparison, and a seeded equal-norm random source state, with matched kernel shapes. The ISO recipient retains its live contrast as a negative comparison. The freeze requires positive independent discovery lower bounds at both readouts, signed holdout target advantages, matched restoration attenuation comparisons, and separate numerical resolution. SmolLM2 retains its bounded discovery status.

```bash
python -m aspd.multimodel.cli.freeze_granite_month_preparation \
  --prepared ../experiment-b-month-component-v1-prepared-packed \
  --discovery ../experiment-b-native-preparation-v1-discovery-retry/granite \
  --output ../experiment-b-native-preparation-v1-granite-frozen
python -m aspd.multimodel.cli.trace_native_month_preparation \
  --config "$CONFIG" --prepared ../experiment-b-month-component-v1-prepared-packed \
  --model granite --split heldout --scope granite-written-validation \
  --plan ../experiment-b-native-preparation-v1-granite-frozen \
  --output ../experiment-b-native-preparation-v1-granite-confirmation
```

## Independent Gemma confirmation

Job 53446377 sealed 672 source profiles, 480 local measurements and 48 written date-corridor cases. Its runner took 259.80 seconds with 63.53 GiB of peak PyTorch reserved GPU memory. The clean receiving coefficient is reproduced exactly at every local measurement. The worst independent clean V capture discrepancy is 5.01e-6, and all 48 target removal messages resolve above ten times their per-case floor. [Sealed records](aspd_v31_experiment_b_month_mechanism_assets/local-confirmation/manifest.json) · [Paired summary](aspd_v31_experiment_b_month_mechanism_assets/local-confirmation-summary/summary.json)

| Exact local edge | Signed normalized Down change [95% CI] | Advantage over matched learned [95% CI] | Advantage over random norm [95% CI] |
|---|---:|---:|---:|
| L14 Gate/MID:7417 → L14 Down/MID:27, day-first | +0.15774 [0.14623, 0.16843] | +0.01105 [0.00535, 0.01681] | +0.13070 [0.11758, 0.14297] |
| L14 Up/MID:27 → L14 Down/MID:27, day-first | +0.42325 [0.39111, 0.45485] | +0.42017 [0.38811, 0.45134] | +0.41013 [0.37747, 0.44167] |
| L14 Up/MID:27 → L14 Down/MID:27, ISO | +0.23208 [0.20849, 0.25309] | +0.23179 [0.20853, 0.25315] | +0.22481 [0.20206, 0.24504] |

Every row qualifies over 24 independent families. Each source and receiver is jointly active in 48 date prompts. The ISO Up learned control is active in 46 of 48 prompts, with coverage of all families. The contribution from written Gate/7417 adds a modest effect above a strong learned Gate/1117 comparison. Up/27 has a large effect above both controls in both formats, with a smaller mean in the ISO confirmation than in ISO discovery.

The exact-surface role control gives different support outcomes for the two formats. Written MID:27 is active for 48/48 date, 48/48 same-position code, and 48/48 bare written-label cases. Written MID:7417 is active for 48/48 dates, 48/48 identical-surface codes, and 24/24 early dates, with 0/48 support on bare written labels. ISO MID:27 has 48/48 support on dates, 0/48 on matched-surface codes, 0/48 on bare codes, 1/48 on day numbers, and 0/24 on early dates. ISO same-surface code support was 16/16 in discovery. The independent split shows that surrounding wording can change support at identical native positions. The different role templates and natural pool composition across splits leave contextual interpretation and lexical cue sensitivity both viable.

The written L19 MLP restoration reduces the oriented L22 message by +0.008541 [0.006565, 0.010566]. The attenuation advantage over the active learned restoration comparator is +0.009889 [0.007144, 0.012671], and over the random comparator it is +0.005122 [0.002437, 0.007788]. The query MLP also attenuates, +0.000669 [0.000501, 0.000840]. Its advantage over the random comparator is +0.000382 [−0.000160, 0.000994]. This confirms mediation within the fixed-routing late message and meets only part of the frozen two-readout path criterion. A passive L15 Down/MID:7417 readout responds by mean +0.03521 in the written B corridor. Earlier A evidence and this B corridor effect refer to separate computational claims.

A representative held-out input reads “The permit displays the date: 26 September 2151” and asks which month appears. Gemma's source is token 10, native ID 5225, and the query is token 26. Its exact source anchor is `5887155ffbda66d8ce5fef7e69da08a7b646322aca1109454f066b19537425e9`. Local Gate and Up removals in this case change the raw Down coefficient by +0.16435 and +0.38806 respectively. A within-case signed directional response can run opposite to the family mean once it reaches the later message. This witness's late message fraction is −0.08309 after removal and −0.06011 when the clean L19 MLP write is restored. The paired interval above retains this heterogeneity.

```mermaid
flowchart LR
  G["Gemma L14 Gate/MID:7417<br/>written source token 10"] -->|"Exact .158 written"| D["L14 Down/MID:27 at token 10"]
  U["L14 Up/MID:27<br/>same native source anchor"] -->|"Exact .423 written, .232 ISO"| D
  D -->|"Clamped source intervention"| R["L15–L21 source corridor"]
  R --> M["L19 native MLP at source"]
  M -->|"Clean-restore message attenuation .00854"| V["L22 native V → H1"]
  V -->|"Clean recipient routing"| Q["L22 query at token 26"]
```

The arrow into the L19 native operator is an operation-level total consequence under the corridor boundary. Restoring that operator gives evidence of mediation. The exact local rank-one edges are labeled separately. An earlier time or exact ASPD graph edge inside the corridor remains unresolved.

The role contrast also changes the native ungated projection of Down/27, which separates it from changes in sparse selection alone. In ISO confirmation, the mean projection is −0.6847 for dates and −0.0163 for their same-surface controls. The paired date-minus-code difference is −0.6684 [−0.7010, −0.6324]. Discovery already shows a smaller paired difference of −0.3430 [−0.4042, −0.2782] while retaining both gates. Written confirmation gives −0.1357 [−0.1560, −0.1154] with both supports preserved. The native source state therefore responds to context before the binary gate is applied. Direct wording cues remain a plausible explanation.

## Independent Granite confirmation

Granite confirmed the frozen ISO-to-written source contrast in 24 fresh families. The message and query MLP responses both exceed the equal-norm code and random controls. Restoring L32 MLP at the written month token attenuates both responses while retaining the source edit. Attenuation also exceeds applying the same restoration under the matched control source edits. Every projected target message exceeds ten times its case floor. Same-batch identity is exactly zero, and the maximum independent single-versus-batched V discrepancy is 8.06e-5 in the written condition and 1.32e-4 in ISO. [Sealed native cases](aspd_v31_experiment_b_month_mechanism_assets/granite-confirmation/manifest.json) · [Final family intervals](aspd_v31_experiment_b_month_mechanism_assets/final-paired-summary/summary.json)

| Held-out contrast, signed directional fraction | L33 H27 message [95% CI] | L33 query MLP [95% CI] |
|---|---:|---:|
| ISO→written projected target over equal-norm learned code | +0.29793 [0.20383, 0.39301] | +0.18583 [0.13120, 0.24885] |
| ISO→written projected target over equal-norm random | +0.58820 [0.47353, 0.70455] | +0.31016 [0.24281, 0.39229] |
| L32 MLP restoration attenuation | +0.17303 [0.13418, 0.21769] | +0.07938 [0.05746, 0.10265] |
| Target attenuation over learned code attenuation | +0.05124 [0.02559, 0.07931] | +0.01794 [0.00111, 0.03376] |
| Target attenuation over random attenuation | +0.15783 [0.12190, 0.19916] | +0.07243 [0.05175, 0.09568] |
| Written→ISO projected target over equal-norm learned code | −0.23382 [−0.34798, −0.11438] | −0.17752 [−0.24349, −0.11270] |

The independently supported computation is a source-side transformation by Granite's L32 MLP that helps a projected numerical-month change affect the written recipient's late value message and query MLP. Part of the response follows other source paths. The measurements account for the specific product-code and numerical-day directions used in the intervention. Other lexical or formatting directions and the contribution of earlier computations remain unresolved. The reverse-direction control restores the original asymmetry under the stronger norm-matched protocol.

## Conclusions across models

Gemma has a small local circuit with measured functional specialization. A branch responding to written date-like structure amplifies a late-month-biased Down write, and Up/MID:27 strongly contributes to that same write in both formats. Context can change the native source projection and sparse support for the same numerical tokens. The written late message partially depends on L19 MLP, under the tested corridor. Individual month identity fell short of the frozen causal controls.

SmolLM2 and Granite both use a native source MLP in advance of the late retrieval head, as shown by restoring the clean MLP write after an earlier source change. Their control outcomes differ. The measured Granite ISO-to-written preparation meets the frozen tests for a control-resistant donor change. SmolLM2 retains an exploratory source MLP route with lexical comparison dependence. Exact ASPD correspondences for these native operations remain unresolved.

The strongest common observation is that native source computation prepares month-related content for a later attention message. The documented interventions support model-specific cases of that operation at different boundaries. A shared ASPD semantic supernode, a bidirectional context-independent month code, and a universal complete circuit remain open. The initially proposed early Gemma Taylor parents are now exact, controlled local edges. Earlier computation between those rank-one writes and the source MLP remains partially localized.

## Run accounting and code verification

All executed jobs used one B200 and four allocated CPU cores. The initial preparation audit job 53442818 stayed held with zero allocation. Slurm recorded 15 min 02 s of B200 allocation across the executed stages, including the 19-second native parity stop.

| Slurm job | Stage | Result | Allocation time |
|---|---|---|---:|
| 53443496 | Gemma balanced discovery | 178 profiles, 113 local, 32 corridor | 4:25 |
| 53444637 | Native source discovery initial parity stop | Failed before the first seal | 0:19 |
| 53445259 | Gemma within-active discovery | 224 profiles, 160 local, 32 corridor | 3:24 |
| 53445891 | Equal-shape SmolLM2 then Granite native discovery | 32 cases per model | 1:28 |
| 53446377 | Gemma scoped independent confirmation | 672 profiles, 480 local, 48 written corridor | 4:43 |
| 53446942 | Granite-only scoped independent confirmation | 96 native cases | 0:43 |

Granite confirmation took 35.49 runner seconds and used 12.49 GiB peak reserved GPU memory. The largest reserved-memory footprint was 63.53 GiB during Gemma confirmation. The source payloads are content-addressed by the respective preparation manifests and replay stages. Raw per-case responses, inherited and fresh nomination records, scalar intervals, and output checksums are included. [SHA-256 checksums](aspd_v31_experiment_b_month_mechanism_assets/SHA256SUMS)

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m pytest -q \
  tests/test_temporal_month_corridor.py tests/test_native_month_preparation.py \
  tests/test_month_component_control_selection.py tests/test_month_component_summaries.py \
  tests/test_temporal_internal_edges.py tests/test_temporal_attention_edges.py
```

The final targeted suite passed 26 tests in 18.18 seconds on CPU. Ruff, Slurm wrapper syntax, Git whitespace and artifact checksums passed. Native checkpoints and ASPD step 61,036 were frozen throughout.
