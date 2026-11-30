# Temporal Phase 2 Experiment B · Format-independent date processing

**Research question.** Do Gemma 2, SmolLM2, and Granite 3.3 preserve the same date information across day-first and ISO inputs, and do their candidate circuits have corresponding internal causal interactions?

## Executive summary

The final convergence study adds two findings. Granite supports causal interchange of the month signal in both directions at the last source token after L32, before L33 H27 retrieves it. In Gemma, removing ASPD L14 Down/27 changes a modest fraction of the late month message in both formats under matched controls. The earliest transformation, its complete component circuit and cross-model causal equivalence remain unresolved. [Final convergence investigation](#many-to-one-semantic-convergence)

Across Gemma 2, SmolLM2 and Granite 3.3, the month-retrieval extension identified a late attention head that transports information directly from the date's month tokens to the final query. In eight held-out date pairs per model, swapping this message across formats moved answer preference toward the donor month. The receiver-layer intervention also changed the local MLP write in a month-specific direction. An unrelated month in the prompt exposed substantial differences in source selection across models. The earlier ASPD paths we tested produced small local effects and did not explain the signal in the late heads.

The three models show the same broad computational pattern. A source-to-query attention message feeds a local gated MLP during month retrieval. The source-side transformation of ISO digits, the computation that selects the source, and internal equivalence of the complete mechanism remain unresolved.

## Original results

The original held-out study used 270 prompts from 18 matched groups per model. Its internal diagnostic compared same-date/different-format cosine with changed-date/same-format cosine across eight native decoder block outputs. A negative contrast favored matching the format. The difference narrowed toward the query while remaining negative on average.

| Model | Completed date | Standard suffix | Query | Day-first / ISO retrieval |
| --- | ---: | ---: | ---: | ---: |
| Gemma 2 | −0.06104 | −0.01565 | −0.00248 | 17/18 · 17/18 |
| SmolLM2 | −0.04798 | −0.01196 | −0.00309 | 9/18 · 9/18 |
| Granite 3.3 | −0.04952 | −0.01485 | −0.00681 | 17/18 · 17/18 |

The legacy contribution profiles show a similar initial format advantage. Some suffix profile cosines are undefined when a tracked profile has zero norm. Exact ablation did not qualify in the original experiment. A common suffix could raise similarity, and losing both kinds of information could also narrow the original difference. The original archive preserves each comparison and its 18-group interval by layer and position. See the [Phase 2 report](https://github.com/ntvinh2005/multimodel-ASPD/blob/cc36e5857066f0d9930f5edd87e0f8fe28f51021/docs/multimodel/results/aspd_v3_1_temporal_phase2.md#b--abstract-representation-formation).

## New matched design and validation

There are 120 new matched date pairs, with 60 discovery and 60 confirmation. Each split has 20 independent pairs for each field. The two dates in a pair differ in exactly one field. A and B render the first date in day-first and ISO. C and D render the other date in the same respective formats. Each cell has a no-suffix version and four suffix versions, each with two retrieval questions. This yields 2,400 prompts per split. Dates and wording are disjoint across splits. The preparation excludes dates used in original Experiment B.

Identical suffix comparisons pair a wording with itself. Semantically comparable suffix comparisons use two versions about filing a record. Unrelated suffix comparisons use two versions with different content that omit temporal information. The same and paraphrased query conditions cross with those comparisons. Swapping wording order within each pair removes a fixed association between date, format, and wording. The suffix midpoint is a sentence boundary, with native token positions and lengths recorded for every model.

Each split has 2,400/2,400 aligned date-completion and query positions and 1,920/1,920 aligned suffix midpoint and completion positions. The three tokenizers preserve the causal prefix at every marked position. All answer pairs have distinct native token sequences, with neither answer's token sequence a prefix of the other. Day pairs have matched digit counts. Answers are scored in the original three pinned tokenizers. The frozen ASPD checkpoint is v3.1 step 61,036 with manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The active preparation seal is `f1f5a361049ecb6ba6d69c96f7c1c4915dc39266e65bb13a5882bebd92798a07`. An earlier preparation exposed strict token-prefix overlap in 40 held-out day prompts per model. The revised preparation corrects this before model evaluation and preserves the earlier preparation as a draft.

## Representation analysis

For each group, define (c_{XY}) as the average cosine of the specified cells over both wording assignments. Define (b=(c_{AD}+c_{BC})/2). Then

```text
semantic = (c_AB + c_CD)/2 − b
format   = (c_AC + c_BD)/2 − b
gap      = semantic − format
```

Compute these estimates from the output of every native Transformer block before final normalization, at date completion, suffix midpoint, suffix completion, and query. The no-suffix condition has two valid readouts. Matched-group bootstrap intervals resample date pairs after averaging wording assignments within each pair. No anchored comparison joins native states across models.

A fall in format sensitivity with a persistent semantic contrast across changed wording would support abstraction at the representation level. A reduction seen mainly under common wording would favor surface-form convergence. Both contrasts dropping toward zero would be compatible with dilution. The discovery plan nominates one layer-position per model and field from the largest of the minimum semantic estimates under the two nonidentical suffix controls and paraphrased queries. The confirmation run consumes this sealed plan. The selected site is a bounded patching target even when the estimated contrast is weak.

The intervals are pointwise. Held-out confirmation uses frozen sites, but the reported interval family has no simultaneous multiplicity adjustment. The paired summaries distinguish direct estimates from differences versus controls and include the number of independent groups.

### Measured confirmation results

Each row averages the eight frozen ASPD-covered native layers and 60 independent date pairs, with 20 pairs per field. The raw summaries also contain all decoder layers, all four readout positions, and per-field matched-group intervals. Brackets give 95% paired bootstrap intervals. Use the semantic and format columns together.

| Model | Comparison point and wording | Semantic cosine contrast | Format cosine contrast |
| --- | --- | ---: | ---: |
| Gemma 2 | Date completion, no suffix | 0.00080 [0.00044, 0.00125] | 0.22961 [0.22447, 0.23477] |
| Gemma 2 | Shared suffix completion | 0.00014 [0.00010, 0.00019] | 0.00303 [0.00287, 0.00320] |
| Gemma 2 | Unrelated suffix completion | 0.00002 [0.00001, 0.00003] | 0.00070 [0.00066, 0.00074] |
| SmolLM2 | Date completion, no suffix | 0.00084 [0.00057, 0.00117] | 0.22498 [0.21737, 0.23293] |
| SmolLM2 | Shared suffix completion | 0.00035 [0.00019, 0.00054] | 0.01856 [0.01745, 0.01964] |
| SmolLM2 | Unrelated suffix completion | 0.00007 [0.00004, 0.00010] | 0.00403 [0.00372, 0.00436] |
| Granite 3.3 | Date completion, no suffix | 0.00168 [0.00053, 0.00366] | 0.21140 [0.20477, 0.21755] |
| Granite 3.3 | Shared suffix completion | 0.00073 [0.00032, 0.00141] | 0.00956 [0.00915, 0.00997] |
| Granite 3.3 | Unrelated suffix completion | 0.00013 [0.00006, 0.00024] | 0.00190 [0.00181, 0.00199] |

The format contrast drops sharply even under unrelated suffix wording. The semantic contrast also becomes smaller. Its initial size was already small. These cosine results are compatible with dilution of both signals at the measured positions and leave open date information in smaller subspaces. At the query, replacing both the suffix and query wording with paraphrases reduces the format contrast further in these eight layers. The shared suffix and query can matter, and the narrowing gap alone supplies little evidence of a format-independent code. [Layer-wise figures](aspd_v3_1_temporal_experiment_b_assets/figures/)

## Activation patching and behavioral relevance

Within a model, cache a donor decoder-block output and inject it into the receiver's corresponding native anchor. Use clean inputs and recompute the receiver forward without a reused KV cache. Run both directions between ISO and day-first, same-format/different-date, cross-format/same-date, and seeded random perturbations matched to the donor displacement norm. Paraphrased suffix assignments are swapped in each arm. The two query wordings are counterbalanced across groups.

Each candidate answer is teacher-forced with its actual native token sequence. Margin is donor-date answer log probability minus recipient-date answer log probability. When both answers are single tokens, save the logit margin too. Report recipient accuracy, foil preference, and signed margin shift as distinct quantities. Recovery uses the clean donor-minus-recipient margin range only when both clean inputs favor their true dates. Bootstrap paired differences against each control over matched groups. These interventions test whether information at a location can alter retrieval. Their behavioral results are separate from any cross-model claim about the internal circuit.

### Native patching results

All models prefer the correct month on 80/80 clean prompts in each recipient format in the full confirmation replay. The cross-format residual transplant at the selected query layer makes the donor month the preferred answer on 80/80 in each recipient format. This is transfer of a query readout. In SmolLM2 and Granite, the selected layer is the final decoder block. At that location the intervention can transfer a state directly into the output head.

| Model and query site | ISO → day-first month margin gain | Day-first → ISO month margin gain |
| --- | ---: | ---: |
| Gemma 2, L22 | +14.800 [13.913, 15.694] | +15.118 [14.223, 16.002] |
| SmolLM2, L23 | +9.159 [8.429, 9.900] | +9.159 [8.429, 9.900] |
| Granite 3.3, L39 | +18.394 [16.916, 19.736] | +18.394 [16.916, 19.736] |

Each interval resamples 20 independent month pairs over four recipient prompts per format per pair. Effects exceed matched-norm and same-date controls in all six directions. Gemma day patches at L23 query also shift the mean donor margin by +1.802 and +3.019 nats, with only 0/80 and 10/80 donor preferences. Granite's L39 day patch has a near-zero margin effect. Its two day continuations can share the initial token. A final-layer query patch changes only the first-step logits and has no path to alter later continuation-token scores through the final query state.

The pre-query scan constrained to the eight ASPD layers nominated the date-completion anchor for all nine model–field pairs. That anchor ends on the year in day-first, and on the day in ISO. Same-date controls diagnose important confounds there. Granite L20 day shows +9.587 [8.167, 10.985] nats into ISO on confirmation, and the paired advantage over the same-date control is −0.012 [−0.063, 0.056]. Gemma L9 year passes the discovery screen in both directions. Its confirmation ISO-to-day-first shift is +8.080 [7.359, 8.744] nats, and its advantage over the same-date control is −0.033 [−0.069, 0.008]. SmolLM2 L8 day clears the two controls in both directions on confirmation. Its discovery day-first-to-ISO contrast against same-date is −0.004 [−0.027, 0.015]. This failure to replicate in both splits keeps the result exploratory.

The suffix-only freeze selected one site per field and model from the midpoint or completion of the paraphrased suffix. The receiver and donor have identical native tokens at every selected patched position in the 480 cross-format/different-date confirmation cases per model. Position indices can still differ, and the prompts have preceding context differences. No model–field pair cleared both controls in both directions on discovery. Every absolute mean confirmation gain was at most 0.053 nats. The largest positive gain for SmolLM2 was +0.0328 [0.0148, 0.0512] nats on L12 day transfer into ISO. Its same-date-control contrast was −0.0040 [−0.0193, 0.0134]. These suffix tests provide no reproducible two-way transfer at the nominated neutral-token sites.

**A concrete false positive.** In Gemma confirmation case `heldout/format/040/A/0/0`, the day-first recipient date is 3 March 2046 and the foil year is 2034. The clean margin in favor of 2034 is −10.828 nats. Patching the 2034 ISO donor at L9 date completion takes the margin to +2.115 nats. Patching the **2046** ISO donor takes it to +2.141 nats. The changed-year donor appears to transfer 2034 until the same-date control shows the same preference switch.

## ASPD component, supernode, and circuit discovery

Use a frozen discovery nomination and the original natural BatchTopK contract at compatible aligned positions. The existing implementation provides representative screening, normalized component writes, pooled PRE/MID reference vectors, exact cosine OT, complete linkage, and same-anchor Taylor records. Preserve component membership, route signed Taylor effects through exact anchor joins, and report shared gate IDs separately from model-specific components. An ASPD layer outside the localizable native region is a coverage limitation. Structural candidate discovery requires measured component profiles in that region. The checked code does not substitute historical Phase 2 gates for the new B candidates.

For a component with clean coefficient `e`, the normalized write magnitude is `abs(e) * ||u|| / sigma_matrix`. Per-component selectivity compares absolute differences in this magnitude across the same quartet pair types. Positive selectivity means the corresponding pair is closer than the two different-date, different-format diagonals. This scalar comparison is distinct from the native vector cosine. OT uses the original unnormalized write magnitudes as masses on the top eight positive supports, with at most one support per independent date pair. Complete linkage uses the Phase 2 diameter cutoff of 0.012002102680746701. The holdout audits the frozen partition and reports coverage.

ASPD retains the 8,192-component dictionary, 32 active gates per anchor on average across each 2,048-anchor pool, and the original representative screen and parent selection. The archive representative screen uses three components and β above 0.07. The parent archive keeps up to ten parents per target under its original threshold. The targeted Taylor run uses the first two independently indexed date pairs per eligible field and archived β ranking within each active representative cohort, so edge coverage is limited by that fixed budget.

### Discovery results at Gemma L9

Gemma year retrieval at date completion was the only pre-query site that met the bidirectional discovery screen. It failed the same-date contrast in one confirmation direction, so the following ASPD results characterize an exploratory site. Discovery measures 20 model-specific components at 160 matched anchors across 20 year pairs. The strongest positive semantic-selectivity estimate is +0.00147 for `L09.mlp_down/7419`, with interval [−0.00006, +0.00310]. In contrast, `L09.k/6936` contributes on 80/80 ISO anchors and 0/80 day-first anchors, with respective mean normalized magnitudes 0.3741 and 0. This format signal is compatible with the formats ending on different fields.

The discovery partition has five groups with sizes 6, 4, 1, 4, and 3. The singleton is `L09.mlp_down/7419`. The four multicomponent diameters range from 0.00459 to 0.01079. Two components have positive contributions in only four independent pairs each and are excluded from clustering. Full membership and anchor weights are in [supernodes.json](aspd_v3_1_temporal_experiment_b_assets/summaries/supernodes-discovery.json).

The Taylor run measures 16 graph anchors, eight targets per anchor, and 760 retained parent records. Of these, 26 records have both endpoints in the supernode catalog and reduce to seven distinct directed edges. The day-first format supplies 24 records and ISO supplies two. None of the seven edges is retained in both formats in this sample. This limits the shared-circuit shortlist. It leaves effects below the retained-parent cutoff and unmeasured graph targets open.

| Selected same-anchor Taylor witness | Format | Signed E | Normalized w |
| --- | --- | ---: | ---: |
| `gemma.L09.mlp_gate/2204 → gemma.L09.mlp_down/2204`, `discovery/format/040/A/0/0` | Day-first | −0.019126 | 0.009205 |
| `gemma.L09.mlp_up/7428 → gemma.L09.mlp_down/2961`, `discovery/format/040/C/0/0` | Day-first | −0.010891 | 0.005241 |
| `gemma.L09.q/1499 → gemma.L09.mlp_gate/7428`, `discovery/format/040/D/0/0` | ISO | +0.151671 | 0.004520 |

The C and D witnesses render the same date. Each edge belongs to its own exact anchor, with complete IDs and model-specific endpoints in [internal_taylor.jsonl](aspd_v3_1_temporal_experiment_b_assets/summaries/taylor-discovery.jsonl). The component and supernode drawings preserve that distinction. The ISO attention-to-MLP edge is outside the current exact adapter. [Discovery circuit comparison](aspd_v3_1_temporal_experiment_b_assets/figures/taylor-discovery/gemma-year-date_completion-taylor.png)

### ASPD confirmation

Confirmation measures the same 20 components at 160 anchors across 20 new year pairs. No component has a positive lower interval bound on the scalar semantic contrast. `L09.k/6936` replicates the format contrast at 0.3626 [0.3512, 0.3738]. The positive semantic point estimate for the discovery singleton `L09.mlp_down/7419` reverses to −0.00178 [−0.00464, 0.00000].

Of the five frozen clusters, three lack the minimum nonzero coverage for at least one member. The singleton and the three-member cluster `format-004` have valid held-out support. Their diameters are 0 and 0.00809, respectively. The mean independent coverage across their four components is 18.5 pairs, below the target of 20. This confirmation does not qualify the supernode catalog as replicated. Frozen membership and all exclusion counts remain in the [confirmation audit](aspd_v3_1_temporal_experiment_b_assets/summaries/supernodes-confirmation.json).

Confirmation retains 540 Taylor parent records across 108 targets and 16 exact anchors. The 38 records with both endpoints in the frozen catalog reduce to six unique edges. None is retained in both formats. The candidate `L09.q/1499 → L09.mlp_gate/7428` remains ISO-specific within the observed Taylor samples. The local exact adapter cannot test the intervening attention and residual routes for that edge.

## Internal causal validation

The primary cross-model readout is the response of **nodes inside a specified candidate boundary** to an intervention on an **internal edge**. Retrieval margin is secondary. Whole-node ablation and donor residual patching test behavioral relevance or site transfer and have separate labels.

The receiver-local replay implementation takes a fully declared ordered dependency graph and pure receiver functions with clean external inputs. It verifies no-intervention replay against cached clean values. It patches the source value only in the selected receiver's incoming message. Later receiver functions consume the newly computed internal values. The original source output and other outgoing messages remain at their recomputed values, which stay clean unless legitimately changed by an earlier internal ancestor. Signed response is patched minus clean, divided by independently supplied clean scale plus epsilon.

The native adapter supports same-layer `MLP Gate/Up → Down` edges at one exact token. It captures Gate and Up outputs and the native input to Down, then verifies that the model's own activation and elementwise product reproduce the captured Down input. Within each selected receiver's computation, it adds the difference between intervened and clean rank-one writes to the cached Gate or Up output. This preserves the undecomposed remainder and other component contributions. The receiver's clean binary support is fixed. Tests check that a second receiver of the same source stays unchanged when its edge is untouched. CPU tests cover randomly initialized native Gemma 2, Llama-compatible SmolLM2, and Granite MLP implementations. They establish local adapter correctness on those fixtures. The real frozen-model adapter still requires an input-specific parity check and independent scales before any response estimate is eligible.

Exact attention and cross-layer edge isolation are unavailable in the current adapter. The status stays unavailable until the full residual, attention, normalization, and non-circuit boundary can be validated. A Taylor edge or whole-node perturbation supplies distinct evidence and cannot fill that gap. The generic replay test demonstrates indirect propagation only within an explicitly specified synthetic nonlinear graph. Cross-model comparisons will require correspondence declared before confirmation, retain signed responses and scale, and permit many-to-many correspondences. Shared-gate identity and output changes alone are insufficient evidence of internal equivalence.

No edge met the discovery criterion of recurring in both formats across at least two paired groups. A diagnostics plan separately freezes the two native MLP edges retained in day-first across both discovery groups, Gate/2204 → Down/2204 and Up/7428 → Down/2961. It matches control components by layer and projection, ranks them by differences in measured discovery co-activity and archived β, and chooses with a fixed seed from the three closest. Independent clean scales come from the discovery coefficient observations. Confirmation replays both formats with the same declared boundaries and reports differences in natural support. This evaluates the local day-first effects and the exact isolation procedure. The diagnostic edges remain outside the shared-mechanism shortlist.

### Exact held-out edge results

Job `53397456` returned **1,280 verified response entries** for two two-node boundaries, two formats, 80 anchors per format, and candidate and matched-control interventions. All entries passed native clean reproduction. The maximum measured difference between cached and replayed clean coefficients was exactly 0. The original source coefficients also remained exactly unchanged in every edge intervention. The supported boundaries end at the Down receivers, so the real-model result measures direct local responses. Indirect internal propagation remains unavailable for these boundaries.

| Gemma L9 isolated edge | Day-first | ISO |
| --- | --- | --- |
| `mlp_gate/2204 → mlp_down/2204` | 0/80 both active. No active-edge estimate | 0/80 both active. No active-edge estimate |
| `mlp_up/7428 → mlp_down/2961` | 14/80 both active across 5 date pairs. Mean signed R **+0.4534** [+0.4084, +0.5021] | 66/80 both active across 18 date pairs. Mean signed R **+0.1212** [+0.1120, +0.1302] |

On five matched date pairs with both formats active at corresponding inputs, the second edge's mean day-first minus ISO response was **+0.3175** [+0.2662, +0.3766]. This is evidence for a receiver-local native MLP dependency in both formats under active support. The two surfaces end on different date fields, and the exact effect is larger in day-first on that matched subset. The predeclared matched controls had zero jointly active candidate–control cases, so no paired causal-specificity estimate is available. The experiment identifies a local interaction, with date conversion, behavioral necessity, mediation, and cross-model functional equivalence still unresolved. The complete signed response arrays preserve inactive-support zeros. [Paired comparisons](aspd_v3_1_temporal_experiment_b_assets/summaries/paired-exact-comparisons.json) · [Circuit and response figures](aspd_v3_1_temporal_experiment_b_assets/figures/internal-confirmation/)

## Run status and reproducibility

- **Completed.** Original archived B results verified by manifest and payload hashes. New dataset prepared with the pinned tokenizers and a checked artifact seal. CPU tests exercise split isolation, pairwise contrasts, multi-token retrieval scoring, donor patching, matched-norm controls, and receiver-local intervention.
- **Completed three-model runs.** Pilot `53389619`, full native measurement and patching `53390135`, ASPD-layer pre-query patching `53391077`, and suffix-only patching `53393094`. Each array used one B200 per model. These jobs consumed 41 min 22 s of aggregate B200 time. The full three model jobs took 4:03 to 8:06 elapsed each. Native outputs from full, pre-query, and suffix jobs occupy 140.1 MiB. The pilot peak for verified Gemma replay was 5.11 GiB reserved device memory and 5.5 GiB process RSS.
- **ASPD stages.** Job `53393278` ended after 4:28 at the start of the pinned Pile background stream because the driver inherited native-only offline Hub settings. The initial output is preserved. Retry `53394657` completed in 39:34 using the original Temporal streaming contract and local-only weights. The separate discovery and confirmation offsets require retokenizing the validation stream twice. Maximum Slurm batch RSS was about 4.19 GiB. The pre-query run has one eligible discovery site, Gemma L9 year, whose native selectivity fails confirmation in one direction.
- **Local edge diagnostics.** Job `53397456` completed in 4:38 and sealed 1,280 exact response records. It reused the sealed held-out support without replaying Pile. Both local and shared-shortlist output namespaces are preserved.
- **Verification.** All 13 targeted CPU tests passed. Ruff and Slurm script syntax checks passed. All measured primary artifacts and the retry result were checked against their SHA-256 manifests. Total new B200 allocation time was 90 min 02 s across all successful and failed jobs, with at most three concurrent GPUs.

## Evidence classification before the month extension

All three models have behavioral evidence of date-field retrieval under the new paired scoring setup. Query residuals causally influence the selected answer under full-state patching. The cosine geometry and controlled early-date and suffix interventions leave insufficient evidence for a format-independent representation that consistently drives retrieval at the tested pre-query sites. One Gemma edge has a verified direct component-level effect under active support in both formats. Its functional role is unresolved. No common format-conversion circuit qualifies for circuit-level validation. No comparable internal response matrices across models were established. Output similarity or difference plays no role in those two conclusions.

Base revision `0be2b8130ffb89b364c2f39de3e679a3f54aa52e`, isolated branch `codex/temporal-experiment-b`. The run seals also hash the new source. Preparation, measurement, and patching use distinct output namespaces.

The archived Slurm wrappers under `slurm/multimodel/aspd_v3_temporal_experiment_b*.sbatch` record the reproducible run order, resource limits, model-array mapping, and required environment variables. The native jobs use cached model assets. The component job uses the pinned Pile stream, its original validation hash policy, background pool offset 154, and the next unused pool offset for confirmation. The component wrapper invokes the localized component collector, Semantic OT clustering, and confirmation on the original canonical-anchor support. The local-diagnostic plan is generated from the discovery artifacts by `plan_temporal_format_local_controls` with seed 731027. The exact job runs `validate_temporal_format_edges confirm`, and the paired summary is generated by `summarize_temporal_format_edges`.

| Artifact | Location relative to the Experiment B worktree |
| --- | --- |
| Prepared prompts, answer tokens, canonical and native anchors | `../temporal-experiment-b-v2-prepared-nonoverlap` |
| All-layer readouts and full patching | `../temporal-experiment-b-v2-full-{gemma,smol,granite}-*` |
| Frozen pre-query and suffix-only patching | `../temporal-experiment-b-v2-{prequery,suffix}-{gemma,smol,granite}-*` |
| Complete native-layer and patching summary tables | [Representation CSV](aspd_v3_1_temporal_experiment_b_assets/summary-tables/representation.csv) and [patching CSV](aspd_v3_1_temporal_experiment_b_assets/summary-tables/patching.csv) |
| Figures | [Original and follow-up heatmaps](aspd_v3_1_temporal_experiment_b_assets/figures/) |
| ASPD components, Semantic OT clusters, exact boundaries and replay | `../temporal-experiment-b-v2-circuit-*` |
| Single-format diagnostics, response matrices, and paired statistics | `../temporal-experiment-b-v2-local-diagnostic-*` |

Paths beginning with `../temporal-` identify raw artifacts in the research workspace. The GitHub report includes figures, aggregate result tables, and the linked summaries.

```bash
CONFIG=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
PREP=../temporal-experiment-b-v2-prepared-nonoverlap
python -m aspd.multimodel.cli.evaluate_temporal_format prepare --config "$CONFIG" --output "$PREP"

# Run these measurement commands on an authorized compute allocation.
MODEL=gemma
BASE=../temporal-experiment-b-v2-$MODEL
python -m aspd.multimodel.cli.evaluate_temporal_format measure --config "$CONFIG" --prepared "$PREP" \
  --split discovery --models "$MODEL" --output "$BASE-discovery"
python -m aspd.multimodel.cli.evaluate_temporal_format measure --config "$CONFIG" --prepared "$PREP" \
  --split heldout --models "$MODEL" --plan "$BASE-discovery" --output "$BASE-confirmation"
python -m aspd.multimodel.cli.evaluate_temporal_format patch --config "$CONFIG" --prepared "$PREP" \
  --split heldout --models "$MODEL" --plan "$BASE-discovery" --output "$BASE-patch-confirmation"
python -m aspd.multimodel.cli.plot_temporal_format measure --source "$BASE-confirmation" \
  --output "$BASE-confirmation-figures"
python -m aspd.multimodel.cli.plot_temporal_format patch --source "$BASE-patch-confirmation" \
  --output "$BASE-patch-figures"
```

## Month retrieval extension

This extension asks where the successful query-state patch gets its information. A late query-state swap establishes that the state can influence the answer. It leaves open three different possibilities for the information path. The model could read directly from the date, use intermediate tokens as a relay, or combine both routes. We screened all native decoder layers in each model and then intervened on individual source-to-receiver attention messages. We independently searched eight ASPD-covered layers per model at aligned date fields, delimiters, date completion and the query.

### Matched inputs and freezing decisions

The original hashed preparation was reused. We sampled eight independent month counterfactual groups per split with seed 731041. Each group contains day-first and ISO formats rendered with two month values and otherwise identical calendar fields. The two formats and two month values were tested both without a suffix and with one common neutral suffix, for 64 prompts per split and model. The query phrasing is counterbalanced by group. The primary endpoint is the same model's preference for the correct month over the matched counterfactual month. Both continuations occupy one verified native token in this pilot. The stored offsets identify the written month with one token and the ISO month with two tokens in each tested tokenizer. Reported intervals resample independent date groups 2,000 times. Two prompts from the same group in one direction do not count as independent evidence.

### Native attention measurement and controls

The native trace uses eager evaluation of the pinned model to record post-mask, post-softmax weights and V projection values at all layers. This preserves each model's actual score scaling, positional encoding, masking and grouped-query layout. Forward screening ranks the actual clean month-message norm. Backward screening ranks the magnitude of the local clean gradient of answer preference times the head output. Each screen selects one head and receiver per format on discovery data. These choices are carried to confirmation. Backward nominations based on the full head output can fail the month-specific intervention.

For a head at receiver token $q$, we remove only $\sum_{s\in I}p_{qs}V_s$, where $I$ is the verified source span. When substituting a donor, we insert its weighted mean value scaled by the recipient's clean probability mass on the span. All other messages to this receiver keep their clean values. Other heads and other outgoing messages keep their original values at the edited layer. The primary native perturbation holds clean Q, K and attention weights fixed. It measures content conveyed over an already established route. We compare it with patches for a changed month in the same format, the same month across formats, removal of the day or year, removal of a prefix span, a nearby head matched on activation norm, and receiver perturbations matched on norm. The original and inserted source spans retain their native token coordinates. Full-model replay scores behavioral relevance separately from the internal edge effect. Batched identity arms provide a local reference for BF16 scoring drift.

### Native receiver layer and ASPD measurements

The receiver-layer replay stops at the edited native block. Its clean input residual, other token-position writes and non-target messages are verified against a clean row in the same batch. It recomputes the actual attention output projection, residual pathways, normalization and native gated MLP. A second arm restores the clean MLP write at the same token while preserving the patched attention write. This gives the contribution of the local MLP response to the changed layer output under the specified boundary. The signed projection is measured along the same-format changed-month effect on the matched input. It is a within-model diagnostic. The same-format change defines the reference direction, so a positive alignment with that control can support shared signal within a block but cannot alone identify what the MLP computes.

In the ASPD scan the natural support is the original 2,048-anchor BatchTopK pool with 32 multiplied by 2,048 selected entries for each site. Calibration uses the frozen archive's representative definition. At most four representatives per covered matrix are selected by shared-gate support at marked positions in the first discovery pool, downweighting gates with high archive firing frequency. The confirmation cohort and the Taylor measurement budget are frozen. Measurements of natural coefficients and normalized writes cover the aligned positions. Taylor measurements at month end, date completion and the query retain the standard same-anchor score (E), normalization (w) and parent-set rule. They cannot connect different tokens.

The receiver-local ASPD V to O diagnostic tests a different quantity. For each native source token $s$, we subtract the clean rank-one value write only from its transmission to O at $q$. With clean attention fixed, the head-specific change is $-p_{qs}e_{v,s}u_v$, expanded from KV heads to their corresponding query heads. The native target reader $g_{o,q}v_o^\top$ is applied to the resulting change in its input. We report signed patched-minus-clean coefficient changes and scale the absolute change by $\|u_o\|_2/\sigma_o$. This is a local conditional linear calculation, with natural binary support fixed at both endpoints. It uses separate source and receiver anchor IDs. The raw records include the clean eager O readout and the archived clean coefficient for auditing numeric differences from the batched backend. The diagnostic leaves the remaining circuit untouched and does not imply that a selected rank-one edge accounts for the native head's entire month response.

Semantic clustering reuses the contribution-weighted distribution over up to eight independently grouped contexts. It uses cosine cost in the concatenated pooled PRE/MID space before gate projection, exact balanced OT, and the existing complete-linkage threshold. Only the discovery-evidence shortlist enters the distance matrix. The confirmation sample can characterize pilot recurrence and has too few independent groups for a qualified semantic catalog.

### Confirmed native month-to-query transport

Each model has one identified native head that carries month information from the original date span to the final retrieval-query token in both tested formats. Selection was independent across models. To isolate the information in the message, the key contrast replaces it with either the other month's value message or the same month's value message from the other format, at the same recipient attention mass. The changed-month donor lowered preference for the recipient month relative to the same-month donor in every model and format. The comparison with removal-sized random perturbations also supports a contribution of the clean date-month message. Probabilities are conditional on the two matched single-token answer candidates. The table uses the equivalent difference in logits.

| Model | Native head, zero-based | Recipient format | Changed-month minus same-month cross-format patch, no suffix [95% CI] | Same contrast with common suffix [95% CI] | Month removal minus matched norm, no suffix [95% CI] |
| --- | --- | --- | ---: | ---: | ---: |
| Gemma 2 | L22 H1 | Day-first | −1.52 [−1.85, −1.15] | −1.98 [−2.45, −1.47] | −0.66 [−0.81, −0.50] |
| Gemma 2 | L22 H1 | ISO | −2.03 [−2.33, −1.69] | −1.77 [−2.06, −1.43] | −0.73 [−0.91, −0.56] |
| SmolLM2 | L21 H2 | Day-first | −2.88 [−3.27, −2.46] | −3.10 [−3.54, −2.63] | −1.46 [−1.71, −1.25] |
| SmolLM2 | L21 H2 | ISO | −3.50 [−3.86, −3.14] | −4.15 [−4.52, −3.79] | −1.37 [−1.71, −1.09] |
| Granite 3.3 | L33 H27 | Day-first | −9.73 [−11.83, −7.68] | −6.88 [−8.50, −5.41] | −4.34 [−5.48, −3.29] |
| Granite 3.3 | L33 H27 | ISO | −7.10 [−8.50, −5.73] | −4.75 [−5.64, −3.95] | −2.54 [−3.17, −1.92] |

Each format and suffix row uses eight independent confirmation date groups and 16 prompt directions. The same head responded to both word and numeric source spans within each model. The size of the behavioral effect differs by model and plays no role in matching their internal mechanism. The data support direct retrieval as one route even with a shared neutral suffix. Other routes can still coexist, and the tests leave open where the ISO number was converted to information that the receiver can use.

![Held-out month-message interventions in all three models](aspd_v3_1_temporal_experiment_b_assets/figures/month-native-confirmation.png)

The forward norm screen picked query heads that transferred month preference strongly in SmolLM2 and Granite. Gemma's successful final-query head came from the backward screen. Its two forward nominations, L18 H6 in day-first and L20 H7 in ISO at the last question token, show much weaker changed-month contrasts in confirmation. The ISO backward screen picked L1 H7 in SmolLM2 and L27 H5 in Granite. Their month interventions yielded no reproducible answer-preference transfer of the size seen at the validated query heads. These negative results distinguish a head's influence on the full query state from the contribution carried in its month-source message.

All clean no-suffix inputs favored the correct month in the forced choice. Cross-format different-month patches flipped preference on 0/16 day-first and 0/16 ISO inputs in Gemma, 2/16 and 3/16 in SmolLM2, and 13/16 and 3/16 in Granite. Thus even the successful heads' effects can fall short of changing the winner. The largest batched identity versus single-prompt clean margin discrepancy at these heads was 0.1875 logits. The paired contrasts above use the batched identity references.

| Model | Day-first native source → receiver indices | ISO native source → receiver indices | Mean clean month-span attention mass, day-first / ISO |
| --- | --- | --- | ---: |
| Gemma 2 L22 H1 | 16 → 33 | 19–20 → 35 | 0.161 / 0.236 |
| SmolLM2 L21 H2 | 15 → 32 | 18–19 → 34 | 0.711 / 0.710 |
| Granite 3.3 L33 H27 | 15 → 32 | 18–19 → 34 | 0.723 / 0.625 |

The native positions are zero-based and refer to a single matched witness. Its recipient date is 16 June 2055 and its donor date is 16 April 2055. The shared receiver anchor is `3823cb95c1ffbf110047f384214c7c35e9ea7e38aef15589539ee46a1abdcd76` for day-first and `d511081f823f7159f698cfab87beb70507288ea46b13f4b6dcd90feb8aeecd9a` for ISO. The attention masses summarize the full eight-group no-suffix confirmation set. They are observational weights. The causal comparison edits a message at that receiver and keeps the routing weights fixed.

### Isolated receiver-layer computation

The edited head writes through the native attention output projection at the query. Residual addition and the model's native normalizations deliver that change to the gated MLP. The MLP write moves in the same direction as a same-format changed-month patch. Holding the clean MLP write at the query changes the block's output while retaining the same counterfactual attention write. This identifies a continuation of the message into local MLP computation. It does not identify which MLP neurons perform a conversion, or establish that the MLP is necessary for the final answer.

| Model and receiver | Day-first MLP signal above same-month control [95% CI] | ISO MLP signal above same-month control [95% CI] | Day-first / ISO change in block-output norm on clean MLP restoration |
| --- | ---: | ---: | ---: |
| Gemma 2 L22 H1 | +0.160 [0.102, 0.222] | +0.215 [0.142, 0.300] | 13.17 / 18.15 |
| SmolLM2 L21 H2 | +33.84 [30.81, 36.52] | +34.07 [30.03, 38.01] | 43.82 / 45.54 |
| Granite 3.3 L33 H27 | +16.80 [12.88, 21.05] | +14.40 [11.13, 17.92] | 3.74 / 3.42 |

The MLP signal is the signed projection of the change in the native MLP write onto the same-format changed-month direction, with the same-month cross-format control subtracted for the same prompt. Each cell uses eight independent groups without suffix. The donor-norm control gives positive paired contrasts with intervals above zero in all six cases as well. Raw MLP and block-output units differ by architecture. Gemma normalizes its MLP write before adding it to the residual, and Granite has residual scaling. The restoration column reports the norm of the difference between block output vectors with live and clean-restored MLP writes. In SmolLM2, a norm-matched random perturbation caused a similar restoration norm but little change in the month direction. The internal comparison therefore uses signed direction and controls in addition to magnitude. [Paired internal results](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/paired-internal-receiver.json)

The diagrams use the exact native indices from the June/April witness above. The first edge labels give the measured mean attention mass for day-first / ISO. The second edges run at the receiver only. Their labels give the paired native MLP responses above. These edges use native replay evidence and have no Taylor scores.

```mermaid
flowchart LR
  G["Gemma 2 · June at 16 or 06 at 19–20"] -->|"0.161 / 0.236"| GH["L22 H1 → native O at 33 or 35"]
  GH -->|"+0.160 / +0.215"| GM["L22 native gated MLP at 33 or 35"]
```

```mermaid
flowchart LR
  S["SmolLM2 · June at 15 or 06 at 18–19"] -->|"0.711 / 0.710"| SH["L21 H2 → native O at 32 or 34"]
  SH -->|"+33.84 / +34.07"| SM["L21 native gated MLP at 32 or 34"]
```

```mermaid
flowchart LR
  R["Granite 3.3 · June at 15 or 06 at 18–19"] -->|"0.723 / 0.625"| RH["L33 H27 → native O at 32 or 34"]
  RH -->|"+16.80 / +14.40"| RM["L33 native gated MLP at 32 or 34"]
```

The native replay reproduced its batched clean readouts exactly in each identity arm. It asserted equality of residual inputs to the chosen block and of all unedited attention-input slots. At the intervention block it verified that edits left every other token's attention, pre-restoration MLP and output writes unchanged. Effects on subsequent blocks were excluded from this internal replay. Behavioral preference was measured in a separate end-to-end run.

### A second month separates retrieval from source selection

We appended an unrelated sentence naming the foil month before the original question in held-out no-suffix prompts. The month in the date, its tokenization and the head nominations stay fixed. These are new prompt variants of the same independent dates, with two wording templates. We removed the recorded date's month message and the distractor month's message separately at the same query receiver. The primary interpretation is within each model.

| Model | Clean correct, day-first / ISO | Recorded-month removal, day-first / ISO | Distractor removal, day-first / ISO |
| --- | ---: | ---: | ---: |
| Gemma 2 | 16/16 / 16/16 | −0.62 / −0.39 | +0.39 / +0.44 |
| SmolLM2 | 2/16 / 3/16 | −0.55 / −0.88 | +0.84 / +0.68 |
| Granite 3.3 | 7/16 / 13/16 | −2.05 / −1.32 | +1.35 / +0.94 |

Values are changes in correct-minus-foil logits, measured against the batched clean arm. Removing the recorded month hurt preference for the right answer. Removing the distractor helped. The same identified head therefore carries evidence for both roles when both are present. The known transport route alone does not solve source selection. Gemma succeeds despite a distractor contribution from this head, while SmolLM2 is usually misled and Granite's success depends on format. Other paths may contribute to those differences. [Gemma distractor results](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/gemma-distractors.json) · [SmolLM2](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/smol-distractors.json) · [Granite](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/granite-distractors.json)

### Earlier ASPD measurements and the tested component paths

The scan measured 672 rank-one components, 224 per model, at 1,112 discovery and 1,108 confirmation anchors. Both splits cover all marked position categories. The Taylor pilot measured 24 anchors and 144 targets per split and retained 1,240 parent records per split. In these measured parents, no month-to-query V→O intervention joined a retained outgoing same-anchor Taylor edge at the exact O receiver. This is an explicit coverage limit. The confirmed native heads at L22, L21 and L33 lie beyond their respective ASPD ranges.

The discovery screen froze eleven format-specific V→O comparisons with active support in at least three independent groups. In confirmation, some effects recur with opposite signed coefficient changes in different component pairs. The sign is in the checkpoint's coefficient orientation. It says how the reader changes under removal, without assigning semantic polarity. Independent support does not qualify a path as selective. No nominated pair had a discovery-matched learned control with disjoint endpoints and joint support at the same model, layer and token coordinates. The matched perturbation control used below is a different control.

| Example frozen V at month → O at query | Format | Active date groups | Mean signed O coefficient change | Mean normalized O change |
| --- | --- | ---: | ---: | ---: |
| Gemma L14 V/5311 → L14 O/4779 | Day-first | 4 | +0.000475 | 0.0000751 |
| Gemma L14 V/5311 → L14 O/4779 | ISO | 4 | +0.000254 | 0.0000403 |
| Gemma L15 V/4616 → L15 O/4779 | Day-first | 2 | −0.000720 | 0.0001216 |
| Gemma L15 V/4616 → L15 O/4779 | ISO | 2 | −0.001240 | 0.0002094 |
| SmolLM2 L13 V/5079 → L13 O/4779 | Day-first | 2 | +0.0000892 | 0.00000185 |
| Granite L21 V/7181 → L21 O/7994 | ISO | 4 | +0.000177 | 0.0000266 |

ASPD source and receiver indices refer to separate native positions in the same sequence and carry separate anchor IDs. The exported exact-identity records include coefficients, token IDs, controls and uncertainty. Taylor records preserve both (E) and (w), with their pooled support and shared anchor. [Component coverage and frozen shortlist](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/component-coverage.json) · [Confirmation Taylor edges](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/confirmation-taylor.jsonl) · [Confirmation V→O effects](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/confirmation-selected-value-receivers.jsonl)

Only the two Gemma pairs in the table passed the discovery screen in both formats. The next replay forced the corresponding O write change at the query and let the receiver's native MLP recompute. Other attention writes and token positions stay clean. The three fixed gate endpoints are the source, receiver O, and the measured MLP reader. The rest of the receiving MLP remains within the native intervention boundary. The study used clean reconstruction, half and full strength, and a random write in a matched direction norm. It recorded 48 source-to-query cases and 2,304 component-arm readouts.

The largest recurring MLP effect in the tested Gemma L14 path was at Down/442. Mean absolute normalized response was $3.33\times10^{-6}$ in day-first and $2.52\times10^{-7}$ in ISO. In both formats the paired interval for improvement over the matched-norm control included zero. The largest measured full-strength witness used V/5311 at native token 15 and O/4779 and Down/442 at query token 32. The local signed change in the O coefficient was +0.000432 and the signed Down change was −0.0000265. Its O clean eager-versus-batched-backend disagreement was about 0.014, much larger than the O intervention effect. We retain this witness as a conditional local path measurement and do not use it as evidence of a robust month-specific transformation. The O write magnitudes after native quantization, including measured zeros, remain in the export. [Isolated ASPD path summary](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/isolated-aspd-path-summary.json)

### Semantic clustering and evidence limits

The discovery shortlist left 34 components with eight independent support groups each. Complete linkage produced 19 clusters, including 15 singletons and multicomponent clusters of sizes 9, 5, 3 and 2. The two-member cluster pairs Gemma L14 O/4779 with SmolLM2 L13 O/4779 at discovery OT distance 0.00719. Their contribution distributions constitute a shortlist for comparison. Only Gemma yielded a two-format V→O path into the nominated O component, and neither early pair was connected to the validated late query head. Confirmation has at most eight independent date groups per member and cannot qualify a semantic catalog under the minimum ten and mean twenty requirements. The cluster artifacts are exploratory. [Exact distances and membership](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/semantic-ot.json)

The strongest supported explanation is direct month-content transport followed by a local query MLP response in each model. The evidence rejects a *required* neutral-suffix relay on these examples. It permits parallel routes, alternative source representations and other consumers. It does not localize the transformation of ISO digits, show how Q/K select the correct field, establish a cross-layer path from a specific ASPD component to the late head, or validate a correspondence between mechanisms across models. Native analysis also leaves numerical answer formatting, other requested fields and non-calendar identifiers outside this pilot. For those questions, the missing causal comparison is an intervention on source-side computation or receiver routing with content held fixed, followed by a measured internal restoration at the late receiver. Earlier Taylor edges alone cannot provide that evidence.

### Checkpoint and release provenance

The source is the original sealed `temporal-experiment-b-format-v2` preparation, digest `f1f5a361049ecb6ba6d69c96f7c1c4915dc39266e65bb13a5882bebd92798a07`. Frozen ASPD v3.1 step 61,036 has manifest digest `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The Experiment B jobs verified the base revision, driver hashes and artifact seals before use.

| Model | Model ID | Model and tokenizer revision | ASPD-covered layers, zero-based |
| --- | --- | --- | --- |
| Gemma 2 | `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | 9–16 |
| SmolLM2 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | 8–15 |
| Granite 3.3 | `ibm-granite/granite-3.3-2b-instruct` | `707f574c62054322f6b5b04b6d075f0a8f05e0f0` | 16–23 |

The native runs use local frozen model files. The ASPD scan preserves the pinned independent Pile validation background, starting at offset zero for this pilot and advancing by the discovery pool count for confirmation. Discovery and confirmation use distinct task groups and background pools. The selection scores, sample IDs, exact anchor rows, frozen cohort, pooled reference vectors and intervention evidence are saved under the new `../temporal-experiment-b-deep-month-*` namespaces. The original run directories and publish commit `18a6b121ee9ea928705e368cd132c36bf0e08ba4` are retained.

| Stage | Slurm job | B200 allocation time |
| --- | --- | ---: |
| Native discovery | 53407855 | 4 min 02 s |
| Frozen native confirmation | 53408351 | 4 min 26 s |
| ASPD discovery | 53408353 | 5 min 21 s |
| Isolated native receiver replays | 53408663 | 3 min 21 s |
| Distractor probe | 53409305 | 1 min 49 s |
| ASPD confirmation | 53409333 | 4 min 46 s |
| Isolated ASPD receiver path | 53409778 | 4 min 17 s |

All 18 scheduled tasks completed successfully. Total allocation time for this extension was **28 min 02 s on B200s**. Jobs requested four CPUs each. The longest task elapsed in 5 min 21 s. Peak PyTorch reserved device memory was **58.1 GiB** and peak process RSS was **5.88 GiB**, both from ASPD confirmation. The raw extension artifacts and derived summaries take about **208 MiB**. The compact published evidence directory contains **3.49 MiB**, excluding the figure and original assets. [Release manifest](aspd_v3_1_temporal_experiment_b_assets/month-retrieval/manifest.json)

The targeted CPU suite passed 22 tests across the original preparation, OT discovery, local MLP edge adapter and the new receiver tests. Tests cover the native Gemma 2, Llama-family and Granite attention adapters, GQA value layout, clamped receiver inputs, zero-strength clean reconstruction, isolated O replay and MLP restoration. Ruff and Slurm shell syntax checks passed. All published month evidence payloads were checked against the staged Git manifest.

The commands below are shown for one model. Native measurement and receiver interventions are repeated independently for `gemma`, `smol` and `granite`. Model replay assumes an authorized CUDA allocation with the pinned cached weights. The native and isolated replay wrappers under `slurm/multimodel/aspd_v3_temporal_experiment_b_month_*.sbatch` document the per-job environment. The ASPD discovery and confirmation scans resolve all three native directories from the provided prefix.

```bash
CONFIG=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
PREP=../temporal-experiment-b-v2-prepared-nonoverlap
PREFIX=../temporal-experiment-b-deep-month
MODEL=gemma

python -m aspd.multimodel.cli.trace_temporal_month --config "$CONFIG" --prepared "$PREP" \
  --model "$MODEL" --split discovery --output "$PREFIX-discovery-$MODEL"
python -m aspd.multimodel.cli.trace_temporal_month --config "$CONFIG" --prepared "$PREP" \
  --model "$MODEL" --split heldout --plan "$PREFIX-discovery-$MODEL" \
  --output "$PREFIX-confirmation-$MODEL"

for MEASUREMENT in discovery confirmation; do
  python -m aspd.multimodel.cli.validate_temporal_month_receiver --config "$CONFIG" \
    --native "$PREFIX-$MEASUREMENT-$MODEL" --output "$PREFIX-receiver-$MEASUREMENT-$MODEL"
done
python -m aspd.multimodel.cli.probe_temporal_month_distractors --config "$CONFIG" \
  --prepared "$PREP" --plan "$PREFIX-discovery-$MODEL" --output "$PREFIX-distractors-$MODEL"

HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 \
python -m aspd.multimodel.cli.measure_temporal_month_aspd --config "$CONFIG" --prepared "$PREP" \
  --native "$PREFIX-discovery" --split discovery --output "$PREFIX-aspd-discovery"
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 \
python -m aspd.multimodel.cli.measure_temporal_month_aspd --config "$CONFIG" --prepared "$PREP" \
  --native "$PREFIX-confirmation" --split heldout --cohort "$PREFIX-aspd-discovery" \
  --output "$PREFIX-aspd-confirmation"
python -m aspd.multimodel.cli.validate_temporal_month_aspd_path --config "$CONFIG" \
  --discovery "$PREFIX-aspd-discovery" --confirmation "$PREFIX-aspd-confirmation" \
  --native "$PREFIX-confirmation" --output "$PREFIX-aspd-path"

python -m aspd.multimodel.cli.summarize_temporal_month \
  --run-prefix "$PREFIX" --output "$PREFIX-aggregate"
python -m aspd.multimodel.cli.plot_temporal_month \
  --summary "$PREFIX-aggregate" --output month-native-confirmation.png
python -m aspd.multimodel.cli.export_temporal_month --run-prefix "$PREFIX" \
  --aggregate "$PREFIX-aggregate" --output "$PREFIX-release"
```

## Many-to-one semantic convergence

The prior results establish transport from the date to the query and a downstream MLP response. This final study asks where a change of month becomes transferable across formats, and whether an earlier ASPD write prepares the information that the native retrieval head uses. The distinction matters because the same head can read two different codes, and interchangeable output tokens can emerge without an earlier shared representation.

### Design and decision rules

The previous eight exploratory date families were reused for selecting layers and fitting probes. The new confirmation set consists of 24 independently drawn date families spanning all twelve months, with two dates, both formats, and four counterbalanced template families. Dates are disjoint from the earlier Experiment B datasets. Each pair holds day and year fixed while changing month. Auxiliary recordings change the prefix, hold the month while changing day and year, or place the same month-looking digits in the day field or a product code. Textual product labels and a lowercase March verb example support lexical checks. Both text and two-digit answers are scored with the actual full native continuation tokens. There are 178 discovery and 532 confirmation prompts, each with three verified aligned boundaries. Coordination across formats uses the semantic field and the exact native span, never an equal-token-index assumption.

At each native layer we save the final month token, mean over the native month span, completed-date boundary, and final retrieval-query token. At each known head we also measure the physical V input, its head-specific value projection, isolated month message, native O write, receiving MLP input and write, and query block input and output. Month-direction cosine compares the two within-format month differences on the same family. Format shift is the average norm separating equal months between formats, divided by the average norm separating different months within a format. A linear probe fit using only discovery data ranks the correct month above the same-family foil on independent examples. It reports supported label coverage separately and keeps nuisance controls and answer styles visible. Neither the geometry nor the probe alone identifies an internal causal computation.

The source-site intervention adds a measured within-format difference to the recipient state. For cross-format different-month trials that difference is the other format's donor-month state minus its recipient-month state. This removes the raw donor format offset without learning a cross-model translation. Same-month controls use a prefix paraphrase, and a separate field-control trial changes day and year. Additional trials use matched lexical or numeric product-code contrasts, digits in the day field, clean identity, and seeded norm-matched noise. Three modes test the final source token alone, a mean-derived edit broadcast over the complete span, and its projection into a four-dimensional basis fit on discovery month directions. These trials test sufficiency of the chosen edit under a specified boundary. They do not test unrestricted replacement of every donor state.

The source replay holds off-span residual states to the clean values at each block boundary. Computations inside the source span remain live. It then reads the changed native V vectors at the confirmed retrieval head. At the destination we recompute only the selected month-span message using the clean recipient Q/K weights and inject it into the clean receiver. The native O projection, residual additions, normalizations and gated MLP run normally. This separates a path through the source-token states from a receiver-local content intervention. No claim is made about which intervening native edge carries the source signal. The late restoration trial reclamps the last source token's value before building the message, leaving earlier source edits intact. At a one-token span this removes the entire edited message.

Primary signed readouts project the intervention-induced message or MLP change onto the naturally observed within-format clean month-change vector, dividing by the squared norm of that vector. This is a directional fraction in a common within-model coordinate system. Positive values point toward the foil month. Values can exceed one or fall below zero. We do not compare raw MLP norms between models. The predefined substantive threshold requires at least 20 independent groups, a lower paired 95% bootstrap bound above 0.10 on both the message and MLP directional fractions, and positive paired contrasts against each recorded control. The same-format changed-month reference must also clear 0.10. Identity error is bounded at 0.00001. At least 90% of cross-format trials must exceed a conservative message-norm floor based on the disagreement between clean single and batched V capture. A site qualifies for bidirectional transfer only if both recipient formats pass. These are pointwise intervals on frozen candidates. No simultaneous adjustment is used.

An early passing source site would support H1 within this path. Targetable transfer only at the receiver would support one aspect of H2 without localizing the transformation. A span-only effect could support the distributed account H3 if smaller interventions fail under comparable strength and the restoration localizes contributions from both positions. H4 remains viable wherever causal transfers fail or are explainable by controls. Showing some shared information does not establish equality of entire computational mechanisms.

![Month-direction geometry and frozen source interventions](aspd_v3_1_temporal_experiment_b_assets/figures/temporal-convergence.png)

The top row traces natural month-direction correspondence by layer. The bottom row shows causal message fractions with 95% paired intervals. The dotted line marks direct editing of the selected retrieval message. Other points use span-derived edits. The outlined Granite points show the L32 final-token edits. The figure does not encode control qualification, which is listed separately in the released results.

### A one-way source transfer in SmolLM2

The earliest tested SmolLM2 source site that passes the full rule is the **ISO month span after L16**, one layer beyond the last ASPD-covered layer. The textual month difference transferred into the numerical span gives a mean signed message fraction of 0.800 [0.752, 0.853] and an MLP fraction of 0.255 [0.225, 0.288] across 24 fresh families. The message advantage is 0.433 [0.358, 0.510] over the numeric product-code contrast. The same-month cross-format control is approximately zero. The day-number control produces some alignment, 0.234 [0.206, 0.265], and falls short of the date-month edit. Earlier L0 source editing fails the day-number comparison. The independently frozen L17 span and L20 span and final-token interventions also pass in this direction.

At L16, restoring the clean V vector at the **last** ISO digit before computing the L21 H2 message reduces the projected effect by 0.790 [0.739, 0.846]. The rest of the source replay remains intervened. This identifies which late message contribution mediates most of the measured transfer under the clamp. It leaves open whether both digits are necessary to prepare that final token naturally. It also leaves open whether a different, earlier untested layer would pass.

The reverse edit into the day-first span gives positive transfer at L16, with message 0.390 [0.357, 0.421] and MLP 0.170 [0.153, 0.185]. A contrast between textual product labels yields a larger matching response, with message 1.042 [1.000, 1.077] and MLP 0.454 [0.432, 0.477]. Thus the numeric-to-text direction fails specificity despite transferring in the predicted direction. The intervention supports one direction of contextual transfer by the source stage, with a lexical shortcut compatible with the reverse direction.

### Bidirectional interchange at Granite's source before retrieval

Granite passes the complete rule in both formats when the edit is made to the final month token **after L32**, directly before the native value projection used by L33 H27. The following values are signed fractions of each model's natural within-format month change. The comparison uses 24 fresh independent families per direction.

| Granite L32 final-token edit | Message fraction [95% CI] | Receiving MLP fraction [95% CI] | Message advantage over product-code control [95% CI] |
| --- | ---: | ---: | ---: |
| ISO donor → day-first recipient | 0.992 [0.949, 1.032] | 0.627 [0.535, 0.716] | 0.056 [0.012, 0.100] |
| Day-first donor → ISO recipient | 0.875 [0.840, 0.914] | 0.493 [0.437, 0.550] | 0.579 [0.545, 0.619] |

Same-month cross-format message changes are near zero in both directions. The margin over the textual product-label control is small in the day-first recipient. The corresponding MLP advantage is 0.034 [0.005, 0.064]. The positive result is therefore specific to the edited final source token under the tested contrasts. A direct cross-format message edit, and the span-mean-derived edit at the same L32 source, do not both beat the contextual controls. The final-token test can isolate a difference that the two-token mean obscures. Earlier tested ISO recipients pass even with an L0 span edit, while day-first recipients fail the earlier sites. L0 edits launch a live downstream source computation and cannot show that a shared representation already exists at L0.

For an explicit witness, the first confirmation family contrasts 27 January 2093 and 27 June 2093. Native indices below are zero-based, and the diagram labels give family means from the matching direction rather than a single prompt's effect.

\`\`\`mermaid
flowchart LR
  G["Granite L32 source · January at 10 or 01 at 13–14"] -->|"Final-token month edit"| V["L33 native V"]
  V -->|"Fixed routing · fraction 0.992 / 0.875"| H["L33 H27 → native O at query 27 or 29"]
  H -->|"Receiving MLP fraction 0.627 / 0.493"| M["L33 native gated MLP"]
\`\`\`

### Value projection increases semantic alignment in all three heads

The native V projection exposes a shared quantitative operation. It maps source residual inputs into the head's value coordinates, where the two formats' month-change directions become more parallel and format shift shrinks relative to month separation. Attention then combines the projected source values under the recipient's routing weights.

| Model | Cross-format month-direction cosine, V input → value → message | Format shift relative to month separation, V input → value → message |
| --- | --- | --- |
| Gemma 2 | 0.560 → 0.832 → 0.901 | 1.809 → 0.821 → 0.514 |
| SmolLM2 | 0.428 → 0.680 → 0.782 | 2.275 → 0.837 → 0.590 |
| Granite 3.3 | 0.595 → 0.883 → 0.933 | 1.930 → 0.578 → 0.461 |

The inputs and values are averaged over each exact native span for this comparison. The paired increase in cosine across the V projection is +0.272 [0.239, 0.303] in Gemma, +0.252 [0.237, 0.267] in SmolLM2, and +0.288 [0.246, 0.328] in Granite. This pinpoints a native operation that favors corresponding month directions in all three models. The projection reads the normalized source states and writes the value coordinates selected for the confirmed head. The actual source-side conversion that produces those states may involve earlier operations. Their change is at the known physical V projection, before the query receiver. The message is additionally attention-weighted. These are representational measurements. The causal interventions independently confirm that the projected value message affects the receiving MLP. Format information still survives, including in the MLP. Granite's native MLP write has format shift / month separation of 1.417. The full vectors remain distinguishable even when their month information can be exchanged.

Gemma's L22 head yields direct-message fractions of 0.978 [0.937, 1.013] into day-first and 0.887 [0.855, 0.922] into ISO. The receiving MLP fractions are 0.100 [0.087, 0.116] and 0.096 [0.076, 0.119]. These fail the prespecified MLP lower-bound threshold. The day-first product-label intervention also gives a similar or larger response. An independently trained linear readout ranks the correct month above the foil on all scored Gemma V-input, value, message and receiving-MLP cases in both directions, illustrating why high probe accuracy is insufficient for the causal claim. April and October are absent from the eight-family discovery fit, so the probe scores 32 of 48 confirmation prompts per direction. The causal analysis includes all 48 prompts per direction and averages the two recipient months within each family for the paired interval.

\`\`\`mermaid
flowchart LR
  G["Gemma month source · January at 11 or 01 at 14–15"] --> V["L22 native V"]
  V -->|"Direct edit fraction 0.978 / 0.887"| H["L22 H1 → native O at query 28 or 30"]
  H -->|"MLP fraction 0.100 / 0.096"| M["L22 native gated MLP"]
\`\`\`

\`\`\`mermaid
flowchart LR
  S["SmolLM2 L16 source · ISO 01 at 13–14"] --> V["L21 native V"]
  V -->|"Fixed routing · fraction 0.800"| H["L21 H2 → native O at query 29"]
  H -->|"MLP fraction 0.255"| M["L21 native gated MLP"]
\`\`\`

The figures show experimentally supported native transport. The arrows at these late layers do not carry ASPD rank-one component identities. Gemma's diagram labels effects that fall short of the full interchange rule. The early part of the SmolLM2 diagram applies to ISO recipients. In all models the native replay widens the loaded BF16 weights to FP32, disables TF32, and uses the same eager backend for clean and intervened data. The captured attention contraction reproduces the native O input exactly. Every tested same-batch identity receiver difference is zero. The maximum clean single-versus-batched V differences are 0.00000638, 0.0000371 and 0.0000607 in Gemma, SmolLM2 and Granite, respectively. These measured differences set the separate conservative effect floors.

### The message transfers under both answer styles

On the fresh core prompts, all models prefer the correct answer on 48/48 cases in each format and each answer style. A supplementary replay uses eight predetermined confirmation families. It applies a span-derived edit one layer before the same head while asking for either a written month or a two-digit month. This is an answer-style control at a fixed source layer. It tests the span-derived edit rather than Granite's independently qualified final-token edit. The answer metric is the change toward the donor's full continuation relative to the same-month control. Numerical candidates can share earlier tokens, so the diagnostic sums all teacher-forced token log probabilities.

| Model | Message fraction advantage, text day-first / ISO | Message fraction advantage, digits day-first / ISO | Donor answer margin gain, text day-first / ISO | Donor answer margin gain, digits day-first / ISO |
| --- | ---: | ---: | ---: | ---: |
| Gemma 2 | 0.467 / 0.990 | 0.467 / 1.038 | 0.612 / 1.856 | 0.030 / 0.035 |
| SmolLM2 | 0.407 / 0.755 | 0.407 / 0.759 | 1.635 / 3.382 | 0.008 / 0.016 |
| Granite 3.3 | 0.532 / 0.954 | 0.532 / 0.952 | 3.995 / 6.379 | 0.017 / 0.029 |

The internal transfer persists for numeric answers, with positive paired intervals for the message contrast in all six model-format conditions. The behavioral effect is much smaller for those answers. Both numeric behavioral intervals include zero in SmolLM2. The results separate transport of month information from its downstream use for each answer style. They leave open whether other heads or later computation support numerical retrieval. [Answer-style summaries and per-case records](aspd_v3_1_temporal_experiment_b_assets/convergence/)

### ASPD source preparation test

The component scan reuses the archived importance and representative rules and extends the previous 672-member cohort with candidates activated on marked source spans. The same 2,048-anchor BatchTopK protocol and pooled PRE/MID reference space are used on separate calibration pools. The observational discovery score compares normalized signed coefficient differences between months with changes under product-code and field controls. Each model nominates at most two candidates per recipient format. Learned controls come from the same logical matrix and are ranked by co-activation coverage and write magnitude on discovery data. A missing active match remains unavailable. Each component ablation subtracts its clean rank-one output at the aligned final source token, retaining binary support and the native undecomposed write. A half-strength arm and a write-norm-matched random control provide independent checks. Replays follow the same off-span and late receiver boundaries used for native interventions. The published per-case records keep active and inactive support, source and query anchor IDs, native token coordinates, pool IDs, normalized writes, signed projections, and FP32 discrepancies. Taylor parents are retained only at the measured source anchor and do not bridge to the query by themselves.

### Gemma ASPD component bridges an earlier layer to the native head

The ASPD run measured 1,104 components at 112 discovery and 336 confirmation source anchors. The cohort contains 364 Gemma, 366 SmolLM2 and 374 Granite components. The frozen confirmation gives 3,456 component-arm readouts and 170 signed Taylor parents for 19 targets at nine distinct source anchors. Twelve model-format nominations reuse the same matched active criteria. Discovery froze comparisons before the fresh holdout scores were examined.

The strongest replicated contribution is **Gemma L14 MLP Down/27 (MID:27)**. Removing its write at the final month token shifts the native L22 H1 message toward the matched foil in both formats and changes the receiving MLP correspondingly. The table conditions on active support and averages per independent date family.

| Gemma L14 Down/27 removal | Active families | Message fraction [95% CI] | MLP fraction [95% CI] | Absolute message advantage over same-matrix learned control [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Day-first | 22 | +0.0476 [0.0284, 0.0676] | +0.00725 [0.00501, 0.00968] | +0.0420 [0.0229, 0.0619] |
| ISO | 18 | +0.0672 [0.0427, 0.0915] | +0.0109 [0.00620, 0.0161] | +0.0637 [0.0383, 0.0884] |

The same-matrix learned controls, L14 Down/774 for day-first and L14 Down/5223 for ISO, are active in those same independent families. The paired absolute MLP contrasts also exceed the learned controls. Both formats exceed the norm-matched control. Half-strength removal shifts the message by 0.0179 and 0.0193, respectively. Restoring the clean L22 V at the final month token returns the measured message and MLP directional responses to zero while retaining the source ablation. Forty of 41 active prompts clear the conservative message-norm floor. The effects are small relative to a clean month change. The experiment identifies an earlier contributing write and an intervenable late mediator. L15–L21 remain a live source-token computation in this replay, so the link across them is total under the declared boundary. It does not identify a direct edge from Down/27 to V or prove that Down/27 performs the numerical-to-month conversion.

The following same-anchor example uses the June rendering in the first held-out family. Gemma's source token is index 11, native ID 4456, and its query is index 28. The source anchor is `f3cb173f00621d4e4cb545248ccdebc2c11716c1777f22458815fb87309367e3`. The Taylor parents below target the same Down/27 write at that exact anchor. They nominate upstream operations for further testing.

```mermaid
flowchart LR
  U["Gemma L14 Up/27 · source 11"] -->|"Taylor E −0.0516, w 0.0462"| D["L14 Down/27 · source 11"]
  G["Gemma L14 Gate/7417 · source 11"] -->|"Taylor E +0.0472, w 0.0422"| D
  D -->|"Clamped source path · L15–L21 unresolved"| V["L22 V · source 11"]
  V -->|"Isolated content · restore V cancels the effect"| H["L22 H1 → O and MLP · query 28"]
```

The June witness's native removal changes the message by a signed fraction of +0.000719 and the MLP by +0.0000492. The stronger means in the table are across active families and are not single-example edge weights. The two local parent links remain Taylor hypotheses. In SmolLM2 and Granite, some components shift the late internal readout, but none of the tested nominations combines adequate independent co-activation, a robust semantic response and learned-control resolution in both formats. Several Granite V effects approach the FP32 floor, and the larger L17 Down/5920 result lacks an active learned control.

The two candidates that passed the discovery role and eight-group OT support screens are Gemma L14 Down/27 and Granite L23 V/4616. Each has nonzero support in 24 fresh families, but their discovery distance is 0.05352, above the unchanged complete-linkage threshold of 0.0120021. They remain separate singleton supernodes. Granite L23 V/4616 also fails the confirmation causal comparison. No new cross-model circuit correspondence qualifies. [Component conditions, contributions, Taylor edges, OT audit and interventions](aspd_v3_1_temporal_experiment_b_assets/convergence/)

### Final assessment

- **Does semantic convergence occur?** Granite shows bidirectional causal interchangeability of a month-related source signal in the tested task. SmolLM2 shows selective transfer into ISO, while its reverse direction remains compatible with a lexical shortcut. Gemma has strong representational correspondence and demonstrated transport, with insufficient evidence for bidirectional source interchangeability under the same criterion.
- **Where does it occur?** The first tested bidirectional site in Granite is the final month token after L32, before L33 H27 reads it. SmolLM2's first qualifying ISO source site is the span after L16. These are localization bounds and do not identify the first layer performing a conversion.
- **What computation produces it?** The known V projections preferentially preserve aligned month differences and reduce relative format variation. Fixed attention transports those value messages to the query and the native MLP responds. The earlier operations that construct the compatible source states remain unresolved.
- **Did ASPD identify a responsible component?** Gemma L14 Down/27 causally contributes to the late signal under a clamped source path in both formats. Its exact upstream transformation and propagation through the intervening layers remain unlocalized. In Granite the strongest bidirectional source effect is outside ASPD coverage and lacks a confirmed upstream rank-one path.
- **Are mechanisms causally equivalent across models?** All three share a broad operation involving V projection, transport and MLP consumption. The different source-control results and the absence of a qualified ASPD correspondence leave cross-model causal equivalence unestablished.

The evidence supports a bounded H1 account for Granite. A conversion occurring only after the query cannot explain the tested source interchange there. The ability to edit one source token at L32 shows that broadcasting the edit over all tokens is unnecessary for this intervention. It leaves distributed preparation possible. In SmolLM2, a later final-token edit can also transfer into ISO. H2 and partially independent processing remain viable explanations for the unqualified directions and sites. These measurements do not rule out additional shared computation beyond the frozen search.

### Reproduce the convergence study

The new dataset is `temporal-experiment-b-convergence-v1`, preparation SHA-256 `fc027cd241422d3a12d33015c11a6b5f4371514e6e9f6a2f98dd564c555043a8`. It uses the frozen native model and tokenizer revisions listed above. ASPD uses the same step 61,036 manifest, `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The preparation uses seed 737019 and stores each model's exact native token and answer IDs, aligned anchor IDs, and document and family IDs. The native and component jobs start from base revision `68ff88d42754be4401bae294c12f667258eb3c25` and verify new driver hashes and the preparation seal on entry. The previous source artifacts remain under their original names.

Run GPU commands using the pinned project environment and the supplied Slurm wrappers. The three native workers each use one B200 and four CPUs. The shared ASPD evaluation uses one B200 to preserve the joint encoder pool. The confirmation and answer-format arrays are limited to two parallel workers so they can coexist with the component job within the three-GPU budget. Native model weights are cached locally. Only the pinned ASPD background source stream needs online access.

```bash
CONFIG=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
B=../temporal-experiment-b-convergence-v1
PREP="$B-prepared"
PREVIOUS=../temporal-experiment-b-deep-month-aspd-discovery
MODEL=granite

python -m aspd.multimodel.cli.evaluate_temporal_convergence prepare \
  --config "$CONFIG" --prior ../temporal-experiment-b-v2-prepared-nonoverlap \
  --historical ../temporal-mechanism-phase2-v1-prepared --output "$PREP"
python -m aspd.multimodel.cli.evaluate_temporal_convergence run \
  --config "$CONFIG" --prepared "$PREP" --model "$MODEL" --split discovery \
  --output "$B-discovery-$MODEL"
python -m aspd.multimodel.cli.evaluate_temporal_convergence run \
  --config "$CONFIG" --prepared "$PREP" --model "$MODEL" --split heldout \
  --plan "$B-discovery-$MODEL" --output "$B-confirmation-$MODEL"
python -m aspd.multimodel.cli.validate_temporal_convergence_answers \
  --config "$CONFIG" --prepared "$PREP" --confirmation "$B-confirmation-$MODEL" \
  --output "$B-answers-$MODEL"

HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 \
python -m aspd.multimodel.cli.measure_temporal_convergence_aspd \
  --config "$CONFIG" --prepared "$PREP" --previous "$PREVIOUS" --split discovery \
  --output "$B-aspd-discovery"
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=1 \
python -m aspd.multimodel.cli.measure_temporal_convergence_aspd \
  --config "$CONFIG" --prepared "$PREP" --previous "$PREVIOUS" --split heldout \
  --plan "$B-aspd-discovery" --output "$B-aspd-confirmation"

python -m aspd.multimodel.cli.report_temporal_convergence \
  --prepared "$PREP" --prefix "$B" --aspd-discovery "$B-aspd-discovery" \
  --aspd-heldout "$B-aspd-confirmation" --output "$B-release"
python -m aspd.multimodel.cli.plot_temporal_convergence \
  --source "$B-release" --output temporal-convergence.png

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m pytest -q \
  tests/test_temporal_convergence.py tests/test_temporal_attention_edges.py \
  tests/test_temporal_format.py tests/test_temporal_format_discovery.py \
  tests/test_temporal_internal_edges.py
```

| Stage | Slurm job | B200 allocation time |
| --- | --- | ---: |
| Native discovery, three tasks | 53424975 | 5 min 44 s |
| ASPD discovery | 53425397 | 7 min 16 s |
| Independent native confirmation, three tasks | 53425812 | 11 min 05 s |
| Answer-style replay, three tasks | 53425904 | 3 min 26 s |
| Independent ASPD confirmation | 53427190 | 8 min 17 s |

All eleven tasks completed successfully. The total was **35 min 48 s of B200 allocation time**. Peak PyTorch reserved GPU memory was approximately **62.2 GiB** in ASPD discovery, and peak process RSS was approximately **5.88 GiB**. Sealed raw data uses **1.67 GiB**. The portable published packet uses **56.5 MiB**. The targeted CPU suite passed 29 tests. Ruff and Slurm wrapper syntax checks passed. [Release checksums and measured source manifests](aspd_v3_1_temporal_experiment_b_assets/convergence/manifest.json)

The commands for one native model are repeated for Gemma 2, SmolLM2 and Granite. Full all-layer tensors and exact run manifests are preserved in separate HPC directories under the prefix above. The GitHub packet includes the raw core confirmation vectors at tested sites, per-case internal and answer intervention readouts, component coefficient arrays at matched source anchors, signed Taylor records, discovery plans, and paired aggregate tables.
