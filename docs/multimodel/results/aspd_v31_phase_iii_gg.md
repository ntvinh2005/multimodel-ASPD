# Phase III-GG — Pairwise natural temporal retrieval

## Scientific result

Gemma and Granite both pass information about the referenced entity through earlier attention computations that influence how a later retrieval head selects a date. On 24 independent families, selectively restoring the receiving query vector reduced the measured routing changes to within the frozen equivalence band of 0.02 attention mass. In both models, a separate edit to the selected source value at the late head moves next-token preference toward an independently changed month while recipient routing stays fixed.

This supports a shared **native computational organization** for the two models in written-date retrieval. It establishes a route from a query-entity message to early retrieval routing and a second route from early retrieval to late routing. The two routes were manipulated separately, often on the same prompt. Joint end-to-end sufficiency, matching ASPD dependencies, and pairwise rank-one universality remain open.

## Admission and data

The researcher authorized the new Gemma–Granite comparison after seeing the Phase III-N behavioral outcomes. Written N1 was therefore admitted using the existing 24-family confirmations. Candidate accuracy, entity switch, assignment swap, and reorder were 100% each in Gemma and 95.8%, 91.7%, 92.7%, and 94.8% in Granite. SmolLM2 scored 80.7%, 61.5%, 60.9%, and 72.9%. The three-model admission decision remains failed. These are controlled candidate rankings. [Phase III-N report](https://github.com/ntvinh2005/multimodel-ASPD/blob/f7f7c1d912e81887b0a964d01edb6199d360bebf/docs/multimodel/results/aspd_v31_phase_iii_n_natural_temporal.md)

The new discovery cohort uses 12 independent families, two written formats and recipient/donor pairs with identical source prefixes and matched native length in both primary models. Initial random names gave 11 eligible families in Gemma and five in Granite. A tokenizer-only candidate name filter was fixed before successful outcome measurement and applied independently to the discovery and confirmation family seeds. This limits the causal estimates to the matched-geometry population. The 24-family circuit cohort has 48 exact query pairs. Family is the resampling unit throughout. Frozen decisions and complete model/tokenizer/configuration pins are in the [protocol](aspd_v31_phase_iii_gg_protocol.md) and [release assets](aspd_v31_phase_iii_gg_assets).

A separate fresh 24-family N2 benchmark passed in both primary models. Three-source candidate accuracy was 97.57% in Gemma and 100% in Granite. Four-source accuracy was 94.27% in Gemma and 98.44% in Granite. Four-source entity-switch, reassignment and reorder paired accuracy was 90.28%, 91.93%, 92.45% in Gemma and 96.88%, 97.92%, 97.92% in Granite. These outcomes establish behavioral generalization. The core circuit was discovered and confirmed on N1, then its frozen receivers were tested on N2. The prospective transfer cohort and the original three-model circuit and transfer cohorts remain sealed.

## Native receiver interventions

The discovery scan covered the full native stacks. It selected Gemma L16 H4 and Granite L19 H24 as the strongest observed covered heads, alongside the historical late heads. Q edits replace the relevant pre-RoPE head slice in an otherwise identical recipient. The native implementation recomputes positions, GQA mapping, mask and full softmax. Other output messages are clamped in the receiver-local assay. Content edits apply the donor-minus-recipient native V slice at the selected month span, multiplied by the clean recipient routing weight. Replay keeps source and other head contributions clean and permits native normalization and the receiver MLP to respond. Learned peer-head, same-entity wording, active irrelevant-source and equal-norm controls are recorded separately. The sign of the attention measure is toward the alternate record. Margin units are natural-log probability difference, equivalent to a logit difference for these single-token candidates.

| Native receiver | Alternate-minus-selected date attention shift [95% CI] | Fixed-routing selected-month margin change [95% CI] | Advantage over equal-norm irrelevant-source content [95% CI] |
|---|---:|---:|---:|
| Gemma L16 H4 | 1.162 [1.069, 1.247] | +0.225 [0.174, 0.281] | +0.090 [0.053, 0.130] |
| Gemma L22 H1 | 0.457 [0.428, 0.487] | +1.525 [1.319, 1.754] | +0.540 [0.426, 0.645] |
| Granite L19 H24 | 1.056 [0.971, 1.148] | +0.042 [0.016, 0.070] | +0.032 [−0.001, 0.068] |
| Granite L33 H27 | 1.549 [1.493, 1.601] | +5.487 [4.789, 6.166] | +2.347 [1.764, 3.011] |

The attention metric is a *change* in a two-record attention contrast, with a possible range of [−2, 2]. All four Q effects beat the frozen peer-head, equal-norm and lexical controls and were resolved on 48/48 pairs. Granite L19 H24's content specificity did not pass its irrelevant-source comparison. Same-batch no-ops were exact. The maximum single-versus-batched head-message L2 disagreement was 0 at both Gemma sites and 0.206/0.562 at Granite L19/L33. The corresponding route L1 maxima were 0 and 0.0392/0.0305. A late-head content-margin advantage does not directly compare magnitude across models. For the selected-month V arm, mean receiving MLP output L2 was 0.106/0.140 at the early/late Gemma sites and 0.442/11.342 at the Granite sites. These norms are within-model diagnostics. The raw intervention records include native token indices and per-arm numerical diagnostics.

In the routing-content factorial, the same alternate-source V edit has a larger margin effect after the Q edit directs the head to that source. The increase is +0.629/+1.512 at Gemma's earlier/later heads and +0.337/+5.486 at Granite's. This demonstrates routing-dependent use of edited content. The assay lacks a full matched comparison against a natural joint recipient and does not establish complete compositionality or functional independence of the learned circuitry.

### Generalization to four records

The four N1 head identities were frozen and replayed on all 24 independent N2 families, with no new head search. Gemma L16 H4, Granite L19 H24 and Granite L33 H27 retained route resolution on 48/48 query pairs. Their mean alternate-record shifts were +1.070 [0.967, 1.177], +1.440 [1.318, 1.562] and +1.384 [1.289, 1.475]. Gemma L22 H1 retained a positive route shift of +0.230 [0.198, 0.262] and exceeded the controls in aggregate, but resolved on only 28/48 pairs. The late heads retained selected-source content advantages over equal-norm irrelevant sources of +0.436 [0.362, 0.504] in Gemma and +1.781 [1.296, 2.254] in Granite. Granite L19 H24 again failed this content specificity comparison. This tests transfer of individual receivers under the four-source geometry. The full sequence of query-side mediated paths was tested on N1.

## Query-side construction and restoration

The backward scan differentiates a later Q's natural alternate-entity direction with respect to earlier head messages from the continuation's entity span. This nominates E1 edges. The controlled follow-up patches only the nominated entity-span message at one receiving position using fixed clean routing. Native layers between that output and the reader stay live. A parallel arm restores the reader's clean Q. The early-to-late intervention begins at the early head's continuation-position output after its Q counterfactual. Source state preservation and receiver parity were verified by the replay. The discovery candidates and criteria were frozen before these frontier outcomes were recorded. The independent families were also used by the separately frozen native Q/V assays above.

| Model | Parent → reader | Total alternate-record routing shift [95% CI] | With reader Q restored [95% CI] | Paired advantage over equal norm [95% CI] |
|---|---|---:|---:|---:|
| Gemma | L15 H7 entity message → L16 H4 Q | +0.124 [0.071, 0.181] | −0.00059 [−0.00094, −0.00029] | +0.122 [0.068, 0.180] |
| Gemma | L16 H4 output → L22 H1 Q | +0.057 [0.047, 0.067] | −0.00032 [−0.00095, 0.00036] | +0.066 [0.057, 0.076] |
| Granite | L18 H4 entity message → L19 H24 Q | +0.143 [0.094, 0.199] | −0.00333 [−0.0052, −0.0016] | +0.141 [0.091, 0.196] |
| Granite | L17 H12 entity message → L19 H24 Q | +0.093 [0.065, 0.124] | +0.00175 [0.0007, 0.0029] | +0.083 [0.047, 0.122] |
| Granite | L19 H24 output → L33 H27 Q | +0.061 [0.038, 0.087] | −0.00099 [−0.0017, −0.0004] | +0.042 [0.009, 0.077] |

All five tests passed the route, norm comparison, restoration attenuation and ±0.02 equivalence criteria. Granite's early-to-late result was weaker in discovery and was predeclared comparative; it cleared the same frozen rule on independent families. Restoring Q leaves substantial margin effects in several arms, including +1.059 of a +1.181 total effect in Gemma's early-to-late test. The restoration identifies the mediator for a specific routing readout. Other routes contribute to the margin. The three Granite upstream and downstream effects are not additive. Learned rank-one mediation and specific train-independent roles such as abstract entity identity remain untested here.

Swapping source names while holding the record dates fixed provided donor keys for an exploratory source-side edit. The edit preserved matching recipient Q and V, recomputed the native denominator, and isolated the intended head's message. The date-span key manipulation shifted route mass by +0.028 [0.010, 0.047] in Gemma L16 H4 and +0.091 [0.009, 0.197] in Granite L33 H27 on the 24-family cohort. Gemma L22 and Granite L19 did not clear the positive route comparison. Assignment-related changes reach the keys in the two positive sites. The donor also changes lexical identity. Source-key construction, its upstream components, and the distinction between pre-query binding and later lexical association remain unresolved.

### Evidence-annotated model graphs

The parent-to-reader edges are E3 bounded totals with E4 selective restoration. The Q-to-route and source-value-to-head tests are E2 receiver-local native edits. Late month-content evidence includes a selective behavioral readout. It does not establish a rank-one semantic carrier. Dash lines in the diagrams denote an unresolved route or an exploratory native dependency. All positions are relative to the exact prepared record; see [same-context witnesses](aspd_v31_phase_iii_gg_assets/same-context-witnesses.json) and the [machine-readable graph](aspd_v31_phase_iii_gg_assets/graph.json).

```mermaid
flowchart LR
  E["Continuation entity span"] --> H15["L15 H7 entity-span message at continuation"]
  H15 -->|"E3/E4 +0.124 attention contrast"| Q16["L16 H4 Q at continuation"]
  K16["Date-span L16 K"] -.->|"exploratory +0.028 attention contrast"| Q16
  Q16 -->|"E2 +1.162 attention contrast"| H16["L16 H4 message at continuation"]
  H16 -->|"E3/E4 +0.057 attention contrast"| Q22["L22 H1 Q at continuation"]
  Q22 -->|"E2 +0.457 attention contrast"| H22["L22 H1 message at continuation"]
  V22["Selected month span L22 V"] -->|"E2 fixed routing +1.525 margin"| H22
  H22 --> M22["L22 receiving native MLP"]
```

```mermaid
flowchart LR
  E["Continuation entity span"] --> H18["L18 H4 entity-span message at continuation"]
  E --> H17["L17 H12 entity-span message at continuation"]
  H18 -->|"E3/E4 +0.143 attention contrast"| Q19["L19 H24 Q at continuation"]
  H17 -->|"E3/E4 +0.093 attention contrast"| Q19
  Q19 -->|"E2 +1.056 attention contrast"| H19["L19 H24 message at continuation"]
  H19 -->|"E3/E4 +0.061 attention contrast"| Q33["L33 H27 Q at continuation"]
  K33["Date-span L33 K"] -.->|"exploratory +0.091 attention contrast"| Q33
  Q33 -->|"E2 +1.549 attention contrast"| H33["L33 H27 message at continuation"]
  V33["Selected month span L33 V"] -->|"E2 fixed routing +5.487 margin"| H33
  H33 --> M33["L33 receiving native MLP"]
```

## ASPD source preparation and matching

The original Gemma/SmolLM2/Granite joint encoder ran two frozen natural 2,048-anchor pools, with original K=32 independently in PRE and MID. It measured 384 tagged anchors, including 96 exact month anchors. The A motif's MID:1117 first component had natural support at 96/96 month anchors, while MID:7417 and PRE:1529 were supported at 48/96 in each model. Gemma Down/MID:27, 50 and 1383 were supported at 44, 22 and 32 month anchors respectively. In SmolLM2 the physical PRE:1529 write is L10 K. The shared binary selection does not distinguish the functions of the separately trained physical factors. The archive-ranked Q/PRE:5960 nominee at Gemma L16 and Granite L19 had nonzero coefficients at month anchors only, so it was ineligible for the continuation-position rank-one query intervention. The native Q result remains undecomposed.

The receiver-local rank-one test removed only the frozen-supported component's weighted contribution from a single head input to O, leaving the native remainder, the source and unrelated receiver messages unchanged. Active learned controls were chosen from the same gate bank and matrix and scaled to the observed target norm. The measured native rank-one coefficient was checked against the joint coefficient. Gemma L16 V/PRE:1529 → L16 H4 at the continuation showed 13/48 resolved active selected-source cases across nine families. The mean head change was 1.440 L2 [1.267, 1.612], receiving MLP change 0.065 L2 [0.057, 0.073], and the clean-answer margin fell by 0.125 [0.087, 0.170]. The signed month-aligned fraction was +0.010 [−0.023, 0.042], with advantage over the stronger control −0.063 [−0.175, 0.022]. No unselected-source arm met the resolution criterion. This establishes a numerical local dependency in a subset. It does not resolve which information V/PRE:1529 carries. Granite L22 V/PRE:1529 occurs after L19 H24 and cannot be its parent. The direct Granite screen sought a measurable L22 head receiver under the same intervention. The numerical outcome is reported under historical-source reuse.

The follow-up screen considered 107 naturally active PRE indices at the continuation in each model. It held recipient support fixed and injected only the candidate's donor-minus-recipient ungated read times its write slice into the frozen native Q receiver. Gemma L16 Q/PRE:4312 and Granite L19 Q/PRE:4312 had support on all 24 discovery pairs. Their mean routing shifts were +0.041 [0.034, 0.048] and +0.089 [0.070, 0.109]. Neither beat the matched same-matrix active and equal-norm controls, and neither resolved at 10× the solo-versus-batch route floor in any pair. The other four model-specific nominees also failed the active-control comparison. A larger shared gate effect cannot be inferred from these small raw changes.

Using the approved top-eight positive contribution weights, pooled shared preprojection references, exact balanced cosine OT and complete-linkage cutoff 0.012002102680746701, the discovery screen grouped Gemma L15 Down/MID:7417 and L16 V/PRE:1529 with Granite L20 Down/MID:7417 and L22 V/PRE:1529. The cross-model paired distances were 0.007046 and 0.003550. Gate/MID:1117 failed at 0.014015. Gemma Down/MID:27 versus Granite L23 V/PRE:4616 failed at 0.023873, consistent with the historical rejection on a different cohort. Six singleton groups are recorded beside the four-member group. The four candidate members each had support in 24 discovery prompts across 12 families. Confirmation support, functional correspondence and rank-one internal interaction remain unverified. These candidates do not qualify as supernodes for a verified pairwise circuit graph. Equivalent signed response matrices and a prospective baseline comparison require at least one eligible crossed rank-one dependency. The prospective cohort remains unopened.

## SmolLM2

The model retained a native temporal route in the 12-family comparison despite failing common behavioral qualification. L18 H13 had a +0.589 [0.520, 0.656] alternate-record shift but resolved on 21/24 pairs. The historical L21 H2 late head showed fixed-routing selected-month margin +0.943 [0.792, 1.107] and advantage over the matched irrelevant source +0.469 [0.396, 0.552], with only 12/24 above the Q route floor. L15 H16 showed little selected-month margin effect. This is discovery evidence of partially usable routing and content. Its relationship to errors and its physical ASPD correspondence remain open. No SmolLM2 outcome changed primary admission.

An independent 24-family matched three-source color control scored 95.14% [90.28%, 99.31%] in Gemma, 97.92% [94.44%, 100%] in SmolLM2 and 100% in Granite under candidate ranking. This weakens an explanation based on a generic inability of SmolLM2 to select between competing records. The color and written-month tasks still differ in surface content. No color-specific causal pathway was isolated.

## Prior evidence and limits

Experiment A verified the structural Gate/Up → Down → V/K dependencies under its own controls. A2 did not establish the numerical identity transfer. B2 established Gemma Down/MID:50 and 1383 source effects for specific months and formats. AB established historical partial E4 mediation through L15 Down/MID:7417 during L14 Down/MID:27 removal. The late bridge through L16 V/PRE:1529 remained unresolved. Granite L32 MLP and L33 H27 historically showed the strongest controls in the ISO-to-written direction. The new written-date N1 data establish native L33 H27 retrieval and do not resolve which ASPD-covered Granite factors produce that late value. [Phase II](https://github.com/ntvinh2005/multimodel-ASPD/blob/a2ed7ff06e0641f18ef6b68ab34c8b5bbc126456/docs/multimodel/results/aspd_v31_next_stage_mechanistic_discovery.md), [AB](https://github.com/ntvinh2005/multimodel-ASPD/blob/27452c080a8078b4839b575529fc75dfe4c7d31d/docs/multimodel/results/aspd_v31_experiment_ab_integration.md), [A2](https://github.com/ntvinh2005/multimodel-ASPD/blob/30ea25921f3419f7962312edca0c8b5e24b3e194/docs/multimodel/results/aspd_v31_experiment_a2_number_month.md), [B2](https://github.com/ntvinh2005/multimodel-ASPD/blob/ac7d70d0d13bd65e4bb64f4047c3833989feb4c7/docs/multimodel/results/aspd_v31_experiment_b2_month_specialization.md), [Native month preparation](https://github.com/ntvinh2005/multimodel-ASPD/blob/304870a5ad5563f0d77143ece3a9ee2f5cafb96e/docs/multimodel/results/aspd_v31_experiment_b_month_mechanism.md)

The five frozen frontier tests were selected from a much larger discovery scan. Discovery intervals are descriptive. No estimate in this report gives the fraction of the full behavior the drawn circuit can reproduce under a circuit-only intervention. Source keys, alternative retrieval heads, missed rank-one support and unmatched components remain viable explanations for residual effects.

### Historical-source reuse in the competitive task

- **Gemma AB corridor.** Removing L14 Down/MID:27 at its clean-supported month anchor changed the L15 Down/MID:7417 read on all 12 jointly supported rows per selection condition. Preserving recipient routing, the reconstructed L22 H1 message shifted by a mean L2 of 0.0779 [0.0519, 0.1058] when selected and 0.0229 [0.0113, 0.0394] when unselected, across eight families. The active learned control had L2 0.0413 [0.0269, 0.0585] on selected rows. Restoring Down/7417 left 0.0772, restoring the full L19 MLP left 0.0576, and restoring the relevant L22 V eliminated the measured change. The 10× solo/batch resolution rule qualified 0/22 selected and 0/22 unselected rows. The batch-size disagreement had L2 max 0.1325. These values are descriptive and the small historical mediation is unresolved here. The corridor clamps off-month positions, so it cannot test a route through an intermediate position of the same record. The B2 support measurements do not establish competitive-task causal reuse of Down/50 or Down/1383.
- **Granite A readout.** At 48 supported anchors, the discovery screen selected an L22 receive-head candidate separately for each prompt using clean routing and the rank-one write norm. At 35/48 supported anchors the natural month direction was below the required numeric margin. At the remaining 13, removing V/PRE:1529 changed the readout but never exceeded 10× clean single-versus-batched L2 drift. No L22 ASPD source contribution to L33 H27 was confirmed. Layer 22 is downstream of the covered L19 retrieval head, so this component cannot explain the L19 route.
- **SmolLM2 errors.** Five out of 24 geometry-matched recipient rows preferred the wrong candidate. L18 H13 showed mean routing shifts of 0.593 in those rows and 0.588 in the 19 correct rows. L21 H2 shifted 0.195 and 0.295 respectively. These are small post hoc splits of correlated prompts. They provide no controlled attribution of behavioral failures to a particular operation.

### Decision

The evidence supports a two-model native subcircuit that uses earlier query-entity messages to help construct retrieval queries and whose late retrieval heads receive month-sensitive content. Physical rank-one confirmation is blocked by controlled and numerical failures of the active continuation-position Q candidates, weak controlled month selectivity for the Gemma V component, and numerical resolution in the Granite value and Gemma AB replays. No adjusted cutoffs or support requirements were used. A valid ASPD-level universality or prospective discovery-efficiency experiment requires a new preregistered physical candidate with reliable within-model routing or content effects against controls.

## Reproducibility

The frozen checkpoint is v3.1 step 61,036, manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. Models are Gemma 2 2B IT, SmolLM2 1.7B Instruct and Granite 3.3 2B Instruct, with the immutable revisions recorded in the preparation manifests. Original source weights and configuration were used. No Qwen or training was used. Native jobs use one RTX PRO 6000 or B200 each. Full joint encoding used one B200 and required 57.26 GiB of reserved device memory, with a 255.5-second measured command runtime and 4:33 Slurm allocation. Observed native confirmed jobs used about 5.26 GiB or less reserved device memory and about one minute of measured command time. Scheduler allocation and maximum RSS are recorded per run. Peak simultaneous allocation was 3 GPUs and 8 CPU cores, computed from start/end intervals in the Slurm ledger. The 30 allocations used 1,431 GPU-seconds, including failed pilots. Two pre-existing user-held jobs were untouched.

The first native pilots failed on a Tensor/NumPy direction mismatch. First frontier runs failed because an advanced indexing write requires explicit cast to the native BF16 dtype. The first rank-one pilots failed because the directional API returns a structured result. The color preflight also caught a mismatched code hash between preparation and measurement. The retry verified the frozen preparation revision explicitly. These failures are in [Slurm accounting](aspd_v31_phase_iii_gg_assets/slurm.psv). The new revisions reran those stages without using failed results.

Run the commands from the views in the corresponding measured manifests. A path within a model-specific job may differ between the local snapshot and another cluster. The checkpoints, tokenizers and background pool hashes must match. The [joint source revision](https://github.com/ntvinh2005/multimodel-ASPD/tree/d739647945701173382cc3ac9a00a5d533a8b59a) contains the joint encoder, direct rank-one driver and sourced AB corridor.

```bash
cfg=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
python -m aspd.multimodel.cli.trace_phase3n_native --config "$cfg" \
  --prepared "$provenance/gg_confirmation-shape" --behavior "$provenance/registration" \
  --model gemma --nomination "$provenance/native-discovery-gemma" --output "$fresh/native-gemma"

python -m aspd.multimodel.cli.measure_phase3gg_frontier --config "$cfg" \
  --prepared "$provenance/gg_confirmation-shape" --registration "$provenance/registration" \
  --model granite --native-run "$provenance/native-discovery-granite" \
  --frontier-lock "$provenance/frontier-lock" --output "$fresh/frontier-granite"

python -m aspd.multimodel.cli.measure_phase3gg_joint --config "$cfg" \
  --prepared "$provenance/gg_discovery-shape" --registration "$provenance/registration" \
  --background "$sealed_validation_background" --output "$fresh/joint"

python -m aspd.multimodel.cli.measure_phase3gg_value --config "$cfg" \
  --prepared "$provenance/gg_discovery-shape" --joint "$provenance/joint-discovery" \
  --model gemma --output "$fresh/value-gemma"

python -m aspd.multimodel.cli.measure_phase3gg_source_reuse --config "$cfg" \
  --prepared "$provenance/gg_discovery-shape" --joint "$provenance/joint-discovery" \
  --output "$fresh/ab-gemma"

python -m aspd.multimodel.cli.trace_phase3n_native --config "$cfg" \
  --prepared "$provenance/gg_n2" --behavior "$provenance/registration" \
  --generalization "$provenance/n2-decision" --model granite \
  --nomination "$provenance/native-confirmation-granite" --output "$fresh/n2-native-granite"

python -m aspd.multimodel.cli.evaluate_phase3n_temporal screen --config "$cfg" \
  --prepared "$provenance/gg_confirmation-shape" --freeze "$provenance/registration" \
  --pairwise-color-control --model smol --output "$fresh/matched-color-smol"

python -m aspd.multimodel.cli.measure_phase3gg_query --config "$cfg" \
  --prepared "$provenance/gg_discovery-shape" --joint "$provenance/joint-discovery" \
  --model granite --output "$fresh/query-granite"

python -m aspd.multimodel.cli.match_phase3gg_discovery \
  --joint "$provenance/joint-discovery" --output "$fresh/ot"
```

Release JSONL is stored as deterministic gzip. Decompress before feeding it to a CLI; the original manifest hash applies to the decompressed file. The separate SHA256SUMS verifies the release files as stored. Unopened cohorts are represented only by their manifests and seals. Phase II and Phase III-N reports and raw records remain in their original namespaces.

The local validation command was `pytest -q tests/test_phase3n_native.py tests/test_phase3n_temporal.py` (6 passed). The release checks compare every published measurement to its original manifest.
