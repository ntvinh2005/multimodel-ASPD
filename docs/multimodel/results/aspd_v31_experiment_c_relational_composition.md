# Experiment C · Relational composition

Stage: expanded-domain discovery completed. The motif is responsive to the wording at the second position of several ordered expressions. Gemma also showed controlled sensitivity to a change of the preceding entity at fixed second endpoint. The new independent confirmation is being prepared.

## Existing evidence

Removing Up/MID:4089 changes Down/MID:4089 at the second endpoint in all six historical temporal and six price families per model. Mean normalized effects were 0.4573/0.3965 in Gemma L16, 0.1892/0.1487 in SmolLM2 L08, and 0.3261/0.3102 in Granite L18. These measurements isolate the computation of the receiving Down component. Range-framed product identifiers also produced large effects in the later discovery run. This calls into question interval specificity.

Gemma L16 and SmolLM2 L08 O/MID:4089 change the local Down/MID:4089 coefficient when the selected attention-output write is removed. Restoring clean Up during the O edit reduces the effect, with a remaining Gate-dependent response inside the declared boundary. The previous attempts to change numerical identity through donor V paths did not consistently exceed control and precision checks. The measured Granite L22 path occurs after the L18 MLP. The old endpoint-binding confirmation remains separately sealed. [Experiment C endpoint binding](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md).

The independent team audit of the existing natural test archive found MID:4089 support at 128 of 100,352 aligned anchors, MID:4783 at 246, and joint support at 30 anchors in 20 documents. The document-marginal expected overlap was 0.94 anchors. The selected MID:4089 examples placed support on the final digit of the second year in ranges. The selected MID:4783 examples placed support on the final digit of standalone years in diverse contexts. These natural examples give a lexical and positional lead at the gate level. The audit is `natural-support-audit.json` from the parallel discovery lead portfolio, SHA-256 `ec48e1a5b53cfb3bc9365f71e9b478b3b811ccb068ed371795e2c22106c81fff`.

## What the two branches read

At the exact second-endpoint position, Gate/MID:4089 and Up/MID:4089 read the same native MLP input. Their frozen read directions are strongly aligned up to the sign of each rank-one factor. Their writes into the Gate and Up projection outputs point in different directions.

| Model and layer | Absolute read cosine | Median over 256 same-MID controls | Percentile among same-MID controls | Signed write cosine |
| --- | ---: | ---: | ---: | ---: |
| Gemma L16 | 0.920 | 0.896 | 76.2 | +0.011 |
| SmolLM2 L08 | 0.976 | 0.954 | 90.2 | +0.001 |
| Granite L18 | 0.918 | 0.912 | 58.6 | −0.032 |

All 256 distinct-MID control pairs fall below the candidate's absolute read cosine in each model. Against same-MID controls, such alignment is common. This suggests that a common local residual direction drives both rank-one branches. It leaves room for separate information in their unaligned directions, and says nothing about earlier transport. Small signed write cosines do not imply disjoint neuron support.

The archived discovery coefficients change along both branches when one endpoint changes. For example, the normalized mean absolute Gate and Up shifts when only the first temporal endpoint changed are 0.017 and 0.018 for Gemma, 0.020 and 0.023 for SmolLM2, and 0.044 and 0.047 for Granite. Eight jointly active families per model preserve the second native token IDs and position. The same branch co-variation occurs in the price, alternate-wording, and framed product controls. These observations motivate testing the consequences of separately editing the two branch writes. They provide limited support for a clean semantic split into one branch that reads context and another that reads entity.

[Frozen factors and geometry controls](aspd_v31_relational_composition_assets/factor-geometry.json) · [Archived branch coefficients and family summaries](aspd_v31_relational_composition_assets/historical-branch-reads.json).

## Discovery design

Eight independent groups contain 80 prompts each. Each group crosses eight semantic domains with ten prompt conditions. Entity domains include years, prices, stock numbers, cities, people, states, colors, and weekdays. The core first/second entity factorial holds two alternate values for each role. It is accompanied by reversal, alternative phrasing, unordered lists, and singleton controls. A second factorial changes the stated context from related to unrelated entries while holding the directional phrase fixed, crosses that context with a changed second value, and tests branch interchange using the context donor and entity donor separately.

The design changes one context adjective in the same-surface contrast. Native positions, token spans, and covariates are recorded for all models. Agreement on this contrast can still arise from sensitivity to that word. A confirmation of contextual role would require independent paraphrases and misleading or neutral controls.

The frozen checkpoint is step 61,036, manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. A family uses one joint three-model natural BatchTopK pool of 2,048 anchors. Existing natural background coordinates 520–527 were measured in the earlier interval extension, before endpoint-binding discovery used 512–519 and reserved 536–559. The background supplies natural support calibration; the current task prompts and arm data are independent of the earlier task measurements.

## Intervention boundary

Within one model, layer and second-entity anchor, the native clean Gate and Up outputs retain their non-circuit terms and reconstruction remainder. The branch test adds the difference of one selected rank-one coefficient times its fixed write factor, before the native activation and product. Down reads the changed hidden state with its clean MID support. All outgoing writes other than the selected Down write stay fixed. The isolated result is read inside the boundary.

```text
edited_hidden = native_activation(clean_gate + gate_delta * gate_write)
               × (clean_up + up_delta * up_write)
edited_down_coefficient = clean_down_coefficient
                          + clean_down_support * Down_read · (edited_hidden − clean_hidden)
```

Arms edit Gate alone, Up alone and both together, or restore one while the other donor edit stays. A zero-edit parity check applies at each receiver. The recorded normalized signed change is patched minus clean times the norm of the Down write factor divided by the prior calibrated matrix scale. Natural gate activity, ungated projection, native token IDs and positions, absolute and signed contributions, and applied write displacement are recorded separately. Precision diagnostics compare same-backend no-ops with independent eager-versus-batched clean reads. We report both the conditional test among active clean and donor anchors and the population support rate.

Two directional controls are used for donor edits. A seeded orthogonal same-norm perturbation tests nonspecific write sensitivity. A learned control uses a jointly active other feature from the same matrix, with a donor change within a factor of four of the proposed write, then equalizes the requested norm. Because controls are selected within each discovery prompt pair, their identity is exploratory. Any later confirmation needs discovery-fixed control selection criteria.

## Discovery decisions

A branch response is usable where the clean and donor terms are active, the perturbation survives the native cast, and the receiver change exceeds measured backend disagreement. We compare signed progress toward the donor, reduction of the recipient-to-donor coefficient gap, and the same outcomes for each matched control. Family, rather than measurement arm, is the independent unit. Low support or failing the empirical noise and control comparisons leaves the corresponding hypothesis unresolved.

To nominate a composition of context and entity information, the single-branch preferences must reverse across the context-only and entity-only donors, the two crossed donors must differ in the predicted direction at the combined target, and matched-control comparisons must replicate on independent families. Joint non-additivity by itself is expected from the native gated MLP. Discovery-only observations will not be treated as confirmation. A targeted earlier path will be nominated only if the branch measurements identify a reproducible input worth tracing.

## Expanded-domain discovery

The MID:4089 support was active on all eight target positions for the directional templates about years, prices, stock numbers, and weekdays. The shared gate was active in two city families and one person family, and inactive in the state and color families. Phase 1 gate support is shared over the aligned model anchor, so these are eight family observations per domain. The same support counts held when the stated relationship changed from related to unrelated at unchanged native tokenization and position. None of the singleton controls activated. In the unordered lists, the temporal numerals supplied five active second-position controls, while each of the seven other domains supplied zero. This narrows the observed preference to selected ordered-expression and lexical families and supplies a non-numeric weekday counterexample to a digits-only detector.

| Reference domain | Active second positions | Gate-only / Up-only removal, Gemma L16 | SmolLM2 L08 | Granite L18 |
| --- | ---: | ---: | ---: | ---: |
| Years | 8/8 | .209 / .260 | .270 / .241 | .125 / .190 |
| Prices | 8/8 | .095 / .126 | .161 / .131 | .103 / .169 |
| Stock numbers | 8/8 | .158 / .215 | .174 / .136 | .095 / .161 |
| Weekdays | 8/8 | .075 / .093 | .087 / .081 | .070 / .123 |
| Cities | 2/8 | .020 / .036 | .004 / .014 | .048 / .050 |
| People | 1/8 | .006 / .019 | .004 / .023 | .025 / .023 |
| States and colors | 0/8 each | — | — | — |

The table reports mean absolute normalized Down response conditional on clean support. The city and person entries are sparse conditional cases. Both native branches contribute to the measured Down read whenever the candidate is broadly supported. The relative branch effect differs across the models, especially in SmolLM2. The archived and new interventions establish the local operation through the native gated product.

### Model-local measured circuits

These diagrams use the price reference family positions and give the mean exact normalized edge responses over the eight discovery families. In family 0, the measured reference is “The entry lists related prices. The field reads from 2650 to 2655.” Positions are zero-indexed. The earlier O interventions have their own cohort and circuit boundary. [Historical O-to-MLP evidence](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md#d-internal-causal-validation).

**Gemma 2**

```mermaid
flowchart LR
    G["L16 Gate · MID:4089 · token 21"] -->|"exact w .095, 8/8"| D["L16 Down · MID:4089 · token 21"]
    U["L16 Up · MID:4089 · token 21"] -->|"exact w .126, 8/8"| D
```

**SmolLM2**

```mermaid
flowchart LR
    G["L08 Gate · MID:4089 · token 20"] -->|"exact w .161, 8/8"| D["L08 Down · MID:4089 · token 20"]
    U["L08 Up · MID:4089 · token 20"] -->|"exact w .131, 8/8"| D
```

**Granite 3.3**

```mermaid
flowchart LR
    G["L18 Gate · MID:4089 · token 20"] -->|"exact w .103, 8/8"| D["L18 Down · MID:4089 · token 20"]
    U["L18 Up · MID:4089 · token 20"] -->|"exact w .169, 8/8"| D
```

### Donor direction and controls

The largest repeatable intervention changed the wording while preserving both values. A paired donor's Gate and Up writes moved the recipient's Down coefficient toward the donor's clean Down. At the price anchors, all seven families with joint support exceeded independent eager-versus-batched disagreement and moved toward the donor for each model. Stock numbers and weekdays supplied additional supported cohorts.

| Discovery price wording change | Normalized donor-gap closure, 95% family CI | Excess closure over active control | Excess closure over norm control |
| --- | ---: | ---: | ---: |
| Gemma L16 | .188 [.114, .267] | .178 [.109, .253] | .183 [.110, .262] |
| SmolLM2 L08 | .093 [.072, .116] | .095 [.073, .120] | .095 [.070, .125] |
| Granite L18 | .134 [.086, .180] | .139 [.087, .186] | .131 [.082, .178] |

This broad contrast changed the introductory clause and the relation markers together, with variable native positions. The independent test holds the introductory clause and both values fixed and filters on matched native position and token IDs. Marker-only, opening-paraphrase, and same-frame role-cue contrasts help localize the effect.

In price family 0, the donor “The prices ranged between 2650 and 2655.” was read at native token 15 in Gemma, 14 in SmolLM2 and 15 in Granite. The signed normalized Down changes at the respective clean recipient positions were −.209, −.065 and +.192. The per-case eager-versus-batch floors were .00861, .00003 and .00036. In the separate weekday family 0, switching from a “Monday to Wednesday” span to “between Monday and Wednesday” yielded signed responses +.030, −.039 and −.019. The effect sign here refers to each stored rank-one factor. The donor-direction decision uses a within-model gap, which is invariant to the factor-sign choice.

Gemma's joint donor patch also moved Down toward a first-value donor at a fixed second token and wording. It did so above precision disagreement in 8/8 temporal and 7/8 stock-number cases. Mean normalized closure was .0428 [.0258, .0592] and .0368 [.0192, .0552]. Paired means exceeded both controls in both domains. This was model-specific. The temporal closure averaged −.018 for SmolLM2 and −.015 for Granite, and Granite's temporal interval excluded zero. Gemma price closure was positive on average but only four of eight responses moved toward the donor above precision disagreement. These tests vary the first numeral at fixed receiver token and include stock numbers to test the domain boundary. They do not independently identify a width, an identity code, or a route from the first position.

Changing the context cue at fixed directional wording produced smaller, heterogeneous effects. Neither the Gate-versus-Up contrasts nor the crossed-donor arms consistently separated context and entity inputs. These outcomes are consistent with the nearly aligned branch read directions. The current causal evidence concerns selected local contributions, with no new supported connection to first-position V pathways.

The sealed run records 5,376 marked model positions, 1,728 within-family intervention pairs and 16,856 arms. It includes 1,728 zero-edit parity checks and 4,920/4,920 exact restoration comparisons. Per-case masks and eager-versus-batch floors are in the raw records. Slurm reported completion with exit 0:0 after 4:32. The process took 257.72 seconds, used 58.25 GiB peak live GPU allocation, and measured the first family in 4.91 seconds. The later families took 2.82–3.12 seconds. Slurm peak host RSS was 3,654,324 KiB. Checkpoint startup dominated runtime.

[Discovery manifest](aspd_v31_relational_composition_assets/discovery-manifest.json) · [Discovery measurements](aspd_v31_relational_composition_assets/discovery-raw.tar.gz) · [Family statistics](aspd_v31_relational_composition_assets/discovery-summary.json.gz) · [Slurm accounting](aspd_v31_relational_composition_assets/discovery-slurm-accounting.txt).

### Frozen confirmation

Two hypotheses are evaluated separately in eight new families. The wording hypothesis predicts that Gate+Up interchange moves Down toward the donor in price, stock-number, and weekday prompts in each model. The preceding-entity hypothesis applies only to Gemma temporal and stock-number contexts. Its donor changes the first value while holding the second token, position and frame fixed. The expected direction in both cases is closure of each within-model donor gap, with positive candidate-minus-control closure. Neither hypothesis predicts the sign of a rank-one factor across models.

The decision rule requires at least six eligible families with natural support at both aligned sites and identical receiver token IDs and position. At least 75% must produce donor-directed progress above backend disagreement with both edits surviving the native cast. At least six paired learned-control and norm-control arms each must be available, with positive lower 95% family bootstrap bounds for both paired differences. Learned controls are chosen from an ordered list frozen by discovery frequency per model, domain and matrix. The first jointly active control with a native donor write within a factor of four is norm-matched. The marker-only, opening-paraphrase, role-cue, and other domain or model contrasts remain secondary.

The frozen run uses fresh background coordinates 528–535 and 224 new prompts. The frame, marker, and role-cue changes keep the complete native recipient token IDs and its position in all 96 model-by-domain combinations. First-value changes preserve all 96 native token sequences and 94 positions. The independent run is Slurm job `53444738`, with one B200, four CPUs and a 10-minute wall limit. The original endpoint-binding confirmation remains separately sealed. [Frozen decisions and learned-control inventory](aspd_v31_relational_composition_assets/confirmation-plan.json) · [Confirmation preparation](aspd_v31_relational_composition_assets/confirmation-preparation-manifest.json) · [Confirmation alignment audit](aspd_v31_relational_composition_assets/confirmation-tokenization-audit.json) · [Confirmation source lock](aspd_v31_relational_composition_assets/confirmation-source-lock.sha256).

## Competing functional hypotheses

| Hypothesis | Evidence after expanded-domain discovery |
| --- | --- |
| C1 · Second-value detection | Support favors the second numerical or weekday item in these frames. Same-value role and alternative-wording contrasts separate this from a token identity alone. The effect of a changed first value in Gemma shows context sensitivity with the receiver token fixed. |
| C2 · First/second argument roles | Reversal retains support in the four strong domains. Sparse support for other entity classes and the role-cue contrast leave generalized role assignment unresolved. |
| C3 · Binding of both entities | Gemma transmits a shift from an altered earlier numeral under a clamped local MLP boundary. There is no verified first-position route or pair-specific transmission. Previous multi-range and native V controls failed. |
| C4 · Order or magnitude comparison | Earlier reversal effects and current natural support are compatible with contextual or lexical slot sensitivity. No controlled causal effect isolates order. |
| C5 · Interval width | Stock and weekday responses, earlier wording dependence, and variable readout at fixed width contradict a width-only explanation. Width computed elsewhere remains open. |
| C6 · Relational frames or surface syntax | The strongest candidate. Changing the wording at fixed entity values transfers large receiver changes through the two writes. Support varies sharply by lexical domain and persists under related/unrelated cues with identical directional wording. |
| C7 · Distinct context and entity channels composed by the MLP | Both branches are causally effective, with nearly aligned local reads and different writes. The measured Gate-versus-Up contrasts lack a consistent context/entity reversal. The selective input split remains unsupported. |

## Reproducibility

Preparation uses seed `610364090`. The same-surface role contrast preserves the complete second-entity tokenization and native position in all 192 model-by-domain-by-family cases. All marked spans align. Each family contains 1,299 to 1,309 task anchors. The two pool allocations in the old endpoint-binding study are separate. The CPU audit reads only the selected frozen factor rows and uses seed `610364091` for the structural controls.

The discovery job is `53442831` on one B200 with four CPUs, with a 12-minute wall limit. A first-family timing guard prevents scaling past the measured resource budget. The checkpoint, input preparation, source files, and reused aligned background are hashed.

[Preparation manifest](aspd_v31_relational_composition_assets/preparation-manifest.json) · [Tokenization audit](aspd_v31_relational_composition_assets/preparation-tokenization-audit.json) · [Prepared discovery records](aspd_v31_relational_composition_assets/prepared-discovery.jsonl.gz) · [Pool memberships](aspd_v31_relational_composition_assets/preparation-pools.json) · [Executed source lock](aspd_v31_relational_composition_assets/discovery-source-lock.sha256) · [CPU tests](aspd_v31_relational_composition_assets/cpu-verification.txt).

```bash
# Run in an isolated Experiment C checkout on HiPerGator.
python_bin=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
config=configs/multimodel/aspd_v3/experiment_c_relational_composition_v1.yaml
reference=configs/multimodel/aspd_v3/induction_mechanism_eval_v1.yaml
checkpoint=$(awk '$1=="checkpoint:" {print $2}' "$reference")
prior=../experiment-c-endpoint-binding/artifacts/endpoint-binding
background=../experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools
export HF_HOME=/blue/thai/share/multimodel-ASPD/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$python_bin" -m aspd.multimodel.cli.prepare_relational_composition \
  --config "$config" --prior-discovery "$prior/prepared-v1" --background "$background" \
  --output artifacts/relational-composition/prepared-rerun
"$python_bin" -m aspd.multimodel.cli.audit_relational_factor_geometry \
  --checkpoint "$checkpoint" --output artifacts/relational-composition/factor-geometry-rerun.json
"$python_bin" -m aspd.multimodel.cli.summarize_relational_composition \
  --prior-discovery "$prior/discovery-v1" --output artifacts/relational-composition/historical-branch-rerun.json
"$python_bin" -m pytest -q tests/test_relational_composition.py tests/test_endpoint_binding.py \
  tests/test_summarize_endpoint_binding.py tests/test_probe_endpoint_messages.py

# After central GPU and CPU admission.
export REPO="$PWD" CONFIG="$PWD/$config" BACKGROUND="$(realpath "$background")"
export PREPARED="$PWD/artifacts/relational-composition/prepared-rerun" FAMILIES=8
export OUTPUT="$PWD/artifacts/relational-composition/discovery-rerun"
export SOURCE_LOCK="$PWD/docs/multimodel/results/aspd_v31_relational_composition_assets/discovery-source-lock.sha256"
export EXPERIMENT_C_RELATIONAL_GPU_AUTHORIZED=1
sbatch --output="$PWD/artifacts/relational-composition/%x-%j.log" \
  slurm/multimodel/aspd_v31_experiment_c_relational_composition.sbatch

"$python_bin" -m aspd.multimodel.cli.summarize_relational_composition \
  --discovery "$OUTPUT" --output artifacts/relational-composition/discovery-summary-rerun.json
```

Recreate the confirmation from a completed discovery rerun before evaluating its new prompts.

```bash
confirmation=configs/multimodel/aspd_v3/experiment_c_relational_confirmation_v1.yaml
driver=aspd.multimodel.cli.confirm_relational_composition
root="$PWD/artifacts/relational-composition"
export FREEZE="$root/confirm-freeze-rerun" PREPARED="$root/confirm-prepared-rerun"
"$python_bin" -m "$driver" freeze --config "$confirmation" --discovery "$OUTPUT" \
  --discovery-preparation "$root/prepared-rerun" --output "$FREEZE"
"$python_bin" -m "$driver" prepare --config "$confirmation" --freeze "$FREEZE" \
  --discovery-preparation "$root/prepared-rerun" --background "$BACKGROUND" --output "$PREPARED"

# After central GPU and CPU admission.
export CONFIG="$PWD/$confirmation" OUTPUT="$root/confirmation-rerun"
export SOURCE_LOCK="$PWD/docs/multimodel/results/aspd_v31_relational_composition_assets/confirmation-source-lock.sha256"
export EXPERIMENT_C_RELATIONAL_CONFIRM_GPU_AUTHORIZED=1
sbatch --output="$root/%x-%j.log" slurm/multimodel/aspd_v31_experiment_c_relational_confirmation.sbatch

"$python_bin" -m aspd.multimodel.cli.score_relational_confirmation \
  --run "$OUTPUT" --freeze "$FREEZE" --output "$root/confirmation-summary-rerun.json"
```
