# Experiment C · Endpoint binding

**Status.** Both bounded discovery runs completed on the frozen checkpoint. They establish a local causal interaction in Gemma and SmolLM2. The tested routes did not qualify as an endpoint-binding mechanism. The 24 independent confirmation families remain sealed.

## A. Executive summary

The strongest historical result is that removing one contribution to the native Up projection reliably changes the selected Down component after the MLP's multiplicative gate. It occurred in all six tested temporal and six price families per model, well above nearby active controls on those prompts. That result identifies a local operation. It leaves the numerical variable carried by the operation unresolved.

Two small V-to-O effects cross from the first number to the second number. The Granite receiver is in layer 22, four layers after the layer 18 MLP. This excludes the specific Granite attention edge as the upstream source of the earlier MLP. The SmolLM2 components share layer 8. There is a plausible residual and normalization route to investigate, with a measured V-to-O response and a separate O-to-Down Taylor witness on some of the same receiving anchors. The original intervention stopped at O. The new direct O intervention shows that the selected O write changes both Up and Down at the second endpoint in Gemma and SmolLM2. Restoring Up reduces part of that Down response. Removing the originally proposed first-endpoint V write produced much smaller downstream effects. Replacing the complete native first-position value message also failed to produce consistent donor tracking above the controls.

The prior integrated report includes the original Phase 2 results, the natural gate profiles, the initial exact tests, and behavior under three scoring protocols. [Experiment C extension at a957ae7](https://github.com/ntvinh2005/multimodel-ASPD/blob/a957ae7031d0ee6393803d1bb04d23ad550543ad/docs/multimodel/results/aspd_v31_experiment_c_intervals_extension.md). [Original Phase 2 report at cc36e58](https://github.com/ntvinh2005/multimodel-ASPD/blob/cc36e5857066f0d9930f5edd87e0f8fe28f51021/docs/multimodel/results/aspd_v3_1_temporal_phase2.md).

## B. Functional hypotheses

| Hypothesis | Evidence and counterexamples | Status |
| --- | --- | --- |
| H1 · Second-endpoint detector | Archived MID:4089 was active on the second token of interest in 24/24 temporal reference families, with 0/24 at each first endpoint, separator, and query. The shared gate contributes one firing observation per aligned input. It fired for 5/24 separate mentions and 18/18 archived product identifiers using range phrasing. | Position and context sensitivity supported. |
| H2 · Endpoint identity | At fixed second value, first-number donor replacements produced small O effects with signed intervals crossing zero in both tested temporal routes. Diagonally translated and equal-width contexts also changed some coefficients. | Identity coding unresolved. |
| H3 · Endpoint binding | SmolLM2 has an attention-to-O effect followed by a same-anchor Taylor dependency from O to Down. No prior restoration tested the composed path from V through these components. The new multi-interval contrast swaps first endpoints at fixed second endpoints and preserves the numeral multiset. | Unresolved. The Granite L22-to-L18 instance is excluded by layer order. |
| H4 · Order comparison | Historical reversal changed the Down coefficient magnitude by roughly −0.348 in Gemma and −0.197 in Granite at fixed absolute width. SmolLM2's paired interval crossed zero. Reversal also changes the second-mentioned numeral. | Order sensitivity in two models is compatible with lexical and identity explanations. |
| H5 · Width computation | The local interaction is strong, but the same two numbers produced different responses in temporal and price contexts. With width preserved, reversal changed responses in two models. The original behavior audit shows large effects of answer format. | A width-only explanation of the measured magnitude is contradicted in those conditions. Computing width elsewhere remains open. |
| H6 · Surface-pattern detection | The archived range-framed product controls and wording sensitivity keep a surface explanation viable. The new dataset includes both same-frame product tags and separate numerical mentions. | Live alternative. |

The new split has 192 prompts across eight discovery families and 576 prompts across 24 confirmation families. Each family uses temporal and price contexts, independent numerical blocks, both endpoint changes, translation, reversal, equal endpoints, alternate wording, separate mentions, product-tag controls, one-number controls, and a two-interval pairing swap. Each family stays inside one 2,048-anchor BatchTopK pool. In every model and both domains, the first-number change and the pairing swap both preserve the complete second-endpoint token IDs in 8/8 discovery and 24/24 confirmation families. The position and token-count comparisons are available by split, condition, role, and tokenizer. [Preparation manifest](aspd_v31_endpoint_binding_assets/preparation-manifest.json). [Tokenization audit](aspd_v31_endpoint_binding_assets/preparation-tokenization-audit.json).

## C. Model-specific paths

Positions marked first and second are native token spans for the designated interval. The numbers below are historical temporal / price mean normalized effects, with conditional sample sizes. The exact native indices and canonical anchor IDs for attention are included in the historical export.

### Gemma 2

~~~mermaid
flowchart LR
  O["L16 O · MID:4089 · second"] -->|"direct O removal changes Up · w .01129/.01074 · 8/8 each"| U["L16 Up · MID:4089 · second"]
  U -->|"isolated w .4573/.3965 · 6/6 each"| D["L16 Down · MID:4089 · second"]
  G["L16 Gate · MID:4783 · second"] -->|"isolated w .0322/.0335 · 1/6 each"| D
~~~

The previous discovery screen did not nominate a first-to-second V/O pair for Gemma. An archive rescreen found L16 O/MID:4089 among the retained same-anchor parents of L16 Down/MID:4089 in 10/12 older discovery and 11/12 older held-out reference prompts. This was a distinct historical dataset. The result independently nominates the Gemma receiver. It provides no cross-token evidence by itself.

### SmolLM2

~~~mermaid
flowchart LR
  V["L08 V · PRE:8147 · first"] -->|"isolated w .001706/.000838 · 5/6 and 2/6"| O["L08 O · MID:4089 · second"]
  O -->|"Taylor w .1830/.1562 · 6/6 each"| D["L08 Down · MID:4089 · second"]
  O -->|"direct O removal changes Up · w .1275/.1137 · 8/8 each"| U["L08 Up · MID:4089 · second"]
  U -->|"isolated w .1892/.1487 · 6/6 each"| D
~~~

In historical held-out temporal family 000, L08 V was at native token 14 and L08 O at token 20. The isolated V→O response had w = 0.002078. The same receiving anchor had O→Down Taylor w = 0.15070. This combination was observed in five temporal and two price families. The two numbers measure different relations.

### Granite 3.3

~~~mermaid
flowchart LR
  U["L18 Up · MID:4089 · second"] -->|"isolated w .3261/.3102 · 6/6 each"| D["L18 Down · MID:4089 · second"]
  V["L22 V · PRE:321 · first"] -->|"isolated w .000446/.000690 · 6/6 and 5/6"| O["L22 O · MID:4089 · second"]
~~~

The old 4783 receiver was a different Down instance at L17. Its predecessor was L17 Gate · MID:4783, with isolated w = 0.0117/0.0150 in one jointly active family per domain. Layer 22 can be assayed for its own downstream circuit. No path from L22 to L18 exists in one forward pass.

[Historical exact records and paired controls](aspd_v31_endpoint_binding_assets/historical-heldout-witnesses.json).

## D. Internal causal validation

The original local Up→Down means had matched active controls of 0.0260/0.0198 in Gemma, 0.0090/0.0101 in SmolLM2, and 0.0162/0.0107 in Granite. Under the previous protocol, all 240 zero-strength held-out arms had exactly zero recorded intervention effect. This establishes same-backend no-op repeatability under that protocol. No historical Experiment C record estimated the eager-versus-batched discrepancy for the V/O effects. Experiment B demonstrated why this matters for small ASPD effects. [Experiment B report](https://github.com/ntvinh2005/multimodel-ASPD/blob/68ff88d42754be4401bae294c12f667258eb3c25/docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md).

The new replay measures a single source V coefficient in the recipient prompt, reconstructs its effect at the selected O reader with native Q/K and masking intact, and checks that the edited run preserves the clean source read. The intermediate scratch forward stops at O input. A separate native forward changes only the selected O rank-one write at the receiving token. This runs through the model's actual residual addition and normalization, then stops before the MLP projections. The clean MLP Gate and Up totals retain every external contribution. Only the declared Up and Gate rank-one deltas are inserted before the native nonlinearity and the chosen Down reader. The test can independently remove O, restore O while retaining the upstream message effect in the record, and restore Up while the declared Gate branch remains live. O restoration checks the boundary and sufficiency of that chosen one-O route. It does not estimate mediation through all native attention components.

The discovery comparisons included independent eager and batched receiver baselines, zero-strength replay, measured displacement after native casting, FP64 accumulation of receiver deltas, an exploratory same-matrix active V control, a matched-norm O perturbation, and exploratory same-matrix Up controls. The two-interval arm can remove a message from the target interval's first endpoint or from the earlier interval. Arrays record separate source, receiving, and donor anchors. The release uses patched-minus-clean for the new receiver deltas and preserves clean-minus-isolated in the historical files.

The confirmation gate requires an applied write whose receiver response exceeds measured backend disagreement and a positive paired candidate-minus-control interval. Families are the resampling units. Binding additionally requires a pair-specific donor or restoration response at fixed second value, including the earlier distractor and surface controls. The first pilot's proposed V route did not qualify. The reserved confirmation families have not been read by a model.

### Discovery pilot on the frozen checkpoint

Job **53425474** completed with exit **0:0** after **5:28** on one B200 and four CPUs. The measurement process recorded 310.09 seconds and **56.57 GiB** peak allocated GPU memory. All **8/8** numerical families completed across three models. The sealed attempt contains **7,344 component profile records**, **240 intervention cases**, **6,126 local arms**, and **1,290 measured attention arms**. Another **25** donor arms were unavailable due to inactive support. All 240 zero-strength attention arms and all 240 zero-strength local removals had exactly zero change. All **829** SmolLM2 downstream O-restoration arms reproduced its clean Down coefficient. Restoring O is a boundary check because only the selected O write is allowed to carry the scratch attention change downstream.

**Direct O to MLP.** At SmolLM2 L08, removing the selected O write perturbed the native residual going into normalization. It reduced the selected Up coefficient and the Down coefficient in all eight temporal and eight price reference families. With Up restored and the selected L08 Gate/MID:4089 branch left active, part of the Down effect remained.

| SmolLM2 direct removal of L08 O/MID:4089 | Temporal | Price |
| --- | ---: | ---: |
| Mean normalized change in L08 Up/MID:4089 | 0.12752 | 0.11366 |
| Mean normalized change in L08 Down/MID:4089 | 0.15372 [0.13722, 0.17318] | 0.12615 [0.11453, 0.14115] |
| Matched-norm O perturbation, Down | 0.00402 | 0.00115 |
| Down with the Up coefficient restored | 0.08452 | 0.06786 |
| Paired reduction after restoring Up | 0.06919 [0.06324, 0.07612] | 0.05830 [0.05369, 0.06416] |

All sixteen direct removals cleared both empirical precision comparisons. The independent family bootstrap intervals are descriptive for this discovery set. The restoration reduced mean absolute Down perturbation by **45% temporal** and **46% price** in the declared boundary. It is a decomposition of this intervention's response, with a remaining Gate-dependent response under the same boundary. Direct O removal also changed Down on framed product IDs, at mean w **0.17003** and **0.10392**. The local computation therefore operates in both range and non-interval lexical contexts.

**Original V source.** Removing SmolLM2 L08 V/PRE:8147 yielded mean O w **0.005006** and **0.004189**. The O effect exceeded the per-prompt eager-versus-batch discrepancy in 5/8 temporal and 4/8 price references. Its paired differences versus exploratory active V controls straddled zero in both domains. The propagated Down shifts averaged **0.000466** and **0.000320**, while mean Down backend discrepancies were **0.002546** and **0.004751**. Only **1/8** temporal and **0/8** price cases exceeded both empirical discrepancies. Granite L22 V/PRE:321 reached O in the constructed scratch replay, but none of the eight temporal or eight price reference effects exceeded O's backend discrepancy. The layer restriction independently excludes L22 as an upstream cause of L18.

**Numerical content and pair interference.** Changing the donor's first value at fixed second value gave **0/8** above-discrepancy O responses in both SmolLM2 reference domains, and **0/7** temporal and **0/8** price in Granite. In the same-four-numerals pairing swap, SmolLM2 O moved toward its donor and exceeded the discrepancy in **2/8** temporal and **0/8** price families. No swapped-first replay cleared both O and Down checks. Removing the earlier distractor had still smaller Down effects. Differing native first-source norms limit conclusions about route selectivity from those removal arms. Changing the pair can also change width or order, so an effect of the swap alone would remain insufficient for binding.

**Non-interval controls.** Exact Up→Down removal retains large effects on framed product IDs in all three models. All eight pairs in each entry were actively supported.

| Model | Temporal reference / product IDs | Price reference / product IDs |
| --- | ---: | ---: |
| Gemma L16 | 0.3386 / 0.4147 | 0.2806 / 0.4064 |
| SmolLM2 L08 | 0.1624 / 0.1569 | 0.1451 / 0.1054 |
| Granite L18 | 0.3818 / 0.4756 | 0.4072 / 0.3967 |

Separate mentions supported 3/8 temporal cases and 0/8 price cases. This distinguishes weaker or missing gate support from the comparable coefficient transfer under the framed product control.

Down at the second endpoint also responded when the first number changed, with the complete native second token sequence, position, and binary support held fixed. Normalized temporal changes were −0.0393 [−0.0683, −0.0121] in Gemma, +0.0566 [+0.0206, +0.0966] in SmolLM2, and −0.0447 [−0.1121, +0.0102] in Granite. These are observational amplitude responses with clean gates already active. They show contextual input beyond gate firing, and do not identify a transmitted numerical code.

[Discovery manifest](aspd_v31_endpoint_binding_assets/discovery-manifest.json) · [Exact per-arm measurements and activating prompts](aspd_v31_endpoint_binding_assets/discovery-raw.tar.gz) · [Family-level summary](aspd_v31_endpoint_binding_assets/discovery-summary.json.gz) · [Slurm accounting](aspd_v31_endpoint_binding_assets/slurm-accounting.txt).


### Bounded alternative search

The archive rescreen nominated Gemma L16 O/MID:4089 independently of the SmolLM2 graph. It appeared as a retained second-endpoint Taylor parent of L16 Down/MID:4089 in 10/12 archived discovery and 11/12 archived held-out prompts. The eight new discovery families also exposed SmolLM2 L08 V/PRE:2735 as an exploratory matched active control in seven relevant cases from only two families. Seven token-level observations therefore did not provide seven independent replications. The old representative profiles did not assay that particular V component.

To test whether the small original V response was specific to the chosen rank-one term, the targeted follow-up also replaced the **complete native first-position V projection**. Clean Q/K, masking, and recipient text were unchanged. The scratch calculation stopped at the receiving O input. Only the selected O/MID:4089 coefficient's rank-one write was then allowed to change at the second position. This is a receiver-isolated test of a whole native message. It is distinct from an isolated ASPD component and from editing the entire network. The alternate SmolLM2 V/PRE:2735 replacement was assayed separately with clean gate support.

The follow-up used the **same eight discovery families** and two model-specific receivers. In the new reference prompts, the source and receiver were native tokens 12 and 18 respectively in both models, with distinct canonical anchor IDs for each exact example. Slurm job **53427916** exited **0:0** in **5:02**, with one B200, four CPUs, and peak allocated GPU memory **56.57 GiB**. It recorded **96 cases** and **96 exact zero-source replays**. The recipient-local O restoration reproduced clean Up and Down in all cases. A CPU fixture independently reproduced the source-message operation with a native projection hook.

Direct removal of Gemma L16 O/MID:4089 changed Up by mean normalized w **0.01129 temporal** and **0.01074 price**, and changed Down by **0.01681 [0.01429, 0.01913]** and **0.01495 [0.01224, 0.01743]**. Both were active in all eight reference families per domain. Restoring Up while allowing L16 Gate/MID:4089 to respond reduced mean Down magnitude by **0.00969 [0.00831, 0.01096]** and **0.00863 [0.00702, 0.01030]**. The direct O→MLP effect also occurred on framed product IDs, with Down w **0.01852** and **0.02286**. This independently measured Gemma boundary supports the same architectural operation identified in SmolLM2 under the selected clean support. The effects differ substantially in magnitude.

| Complete V donor at fixed second value | Mean Down w | O and Down above backend disagreement | Above both and O moves toward donor | Paired Down minus matched-norm control, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Gemma temporal | 0.00000329 | 0/8 | 0/8 | [−0.00001675, +0.00000140] |
| Gemma price | 0.00020706 | 1/8 | 1/8 | [−0.00000372, +0.00027582] |
| SmolLM2 temporal | 0.00077024 | 1/8 | 0/8 | [−0.00341013, −0.00074533] |
| SmolLM2 price | 0.00074324 | 1/8 | 0/8 | [−0.00316643, +0.00014471] |

Changing only the later number left the native first-position V patch exactly zero in both models across all sixteen corresponding reference prompts. This is a causal-mask control. Replacing the whole first-position message with the swapped-pair donor produced no above-discrepancy Down response in Gemma, and 2/8 temporal and 1/8 price responses in SmolLM2 that also moved O toward its donor. Its paired Down intervals versus the matched-norm control crossed zero. The V/PRE:2735 arm was available in three paired-list families per domain and cleared neither model-local pair of O and Down criteria. Full first-position **removal** in SmolLM2 reference prompts cleared both empirical discrepancies in 7/8 temporal and 5/8 price families. In both domains, paired Down differences against matched-norm controls still crossed zero. Removal sensitivity therefore warrants keeping the position as a possible input. The semantic donor results give insufficient evidence that the selected path carries a bound first-endpoint identity.

[Archive alternate scan](aspd_v31_endpoint_binding_assets/archive-alternative-scan.json) · [Focused exact measurements](aspd_v31_endpoint_binding_assets/focused-raw.tar.gz) · [Focused family summaries](aspd_v31_endpoint_binding_assets/focused-summary.json.gz) · [Focused Slurm accounting](aspd_v31_endpoint_binding_assets/focused-slurm-accounting.txt).

## E. Cross-model comparison

The historical three-model observational cluster exceeded the approved OT cutoff on held-out. Zero isolated cross-model edge pairs had independent matches for both endpoints. Numeric IDs are interpreted together with their PRE/MID bank, model, layer, and matrix. The current evidence supports a shared architectural Up-to-Down interaction in the measured local MLPs and a same-layer O-to-MLP causal interaction in Gemma and SmolLM2. The latter uses a fixed selected component in each model. Independent semantic correspondence remains unestablished. It cannot distinguish equivalent numerical computations, equivalent transported content, or a common complete algorithm. The approved semantic OT and same-anchor Taylor settings remain unchanged.

## F. Scientific conclusion

The measured SmolLM2 computation is that a specific attention-output write changes the second token's local MLP input through the native residual and normalization path. Two rank-one MLP branches change, and restoring the Up branch removes part of the response read by Down. The product controls support a computation that is available outside semantic interval tasks. Gemma exhibits the same kind of local interaction at L16. The numerical operand remains unidentified. Neither the original rank-one source, the bounded replacement search, nor the native donor test established a reliable endpoint-specific path into this computation. Endpoint binding, arithmetic, and a shared complete algorithm remain unresolved. Both discovery runs exhausted the predefined search of these candidates. The 24 confirmation families were kept sealed because no source passed the numerical, control, and semantic criteria.

## G. Reproducibility

Frozen checkpoint step 61,036, manifest SHA-256 735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969. New preparation seed 610364089. Discovery uses cached natural pools 512–519. Confirmation reserves distinct cached pools 536–559. Both sets reuse the already sealed cache without replaying the natural validation stream. Preparation hash and pinned model/tokenizer revisions are in the preparation manifest. Scientific split files remain sealed on HiPerGator.

Run from the isolated checkout on HiPerGator. The previous Experiment C directory is named experiment-c-intervals. The local dataset preparation and CPU tests can run with the pinned virtual environment.

~~~bash
python_bin=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
config=configs/multimodel/aspd_v3/experiment_c_endpoint_binding_v1.yaml
background=../experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$python_bin" -m aspd.multimodel.cli.prepare_endpoint_binding --config "$config" \
  --background "$background" --prior ../experiment-c-intervals/artifacts/prepared-v3 \
  --output artifacts/endpoint-binding/prepared-v1
"$python_bin" -m pytest -q tests/test_endpoint_binding.py
bash -n slurm/multimodel/aspd_v31_experiment_c_endpoint_binding.sbatch
"$python_bin" -m aspd.multimodel.cli.summarize_endpoint_binding \
  --discovery artifacts/endpoint-binding/discovery-v1 \
  --output artifacts/endpoint-binding/discovery-summary-rerun.json
~~~

The discovery template verified the source lock before starting on one B200 with four CPUs, inside the 24-CPU aggregate admission limit. The report carries no new confirmation results. The executed discovery code is pinned at [56a1960](https://github.com/ntvinh2005/multimodel-ASPD/tree/56a1960f1bac9fb88a3dc6b97ec156c799d0bb31) and the sealed manifest binds the exact model configuration and previous background cache. The two GPU jobs consumed **10:30** aggregate B200 wall time. They performed no training and used the same frozen three-model checkpoint.

The focused run uses the same config, preparation and background flags as the discovery job. It was submitted with a fresh output directory through its own 12-minute, one-B200 Slurm template. The published focused source lock includes the primary discovery sources and the additional executable. Both manifests and the exact output digests are published.

~~~bash
"$python_bin" -m aspd.multimodel.cli.summarize_endpoint_messages \
  --discovery artifacts/endpoint-binding/focused-discovery-v1 \
  --output artifacts/endpoint-binding/focused-discovery-summary-rerun.json
~~~

[Discovery output checksums](aspd_v31_endpoint_binding_assets/discovery-artifact-lock.sha256) · [Focused output checksums](aspd_v31_endpoint_binding_assets/focused-artifact-lock.sha256) · [Focused code lock](aspd_v31_endpoint_binding_assets/focused-source-lock.sha256).

[Source checksum lock](aspd_v31_endpoint_binding_assets/source-lock.sha256).

[CPU verification](aspd_v31_endpoint_binding_assets/cpu-verification.json).

The combined final CPU suite passed all six dataset, replay, and analysis tests. [Final CPU verification](aspd_v31_endpoint_binding_assets/final-cpu-verification.txt) · [Analysis source checksums](aspd_v31_endpoint_binding_assets/analysis-source-lock.sha256).
