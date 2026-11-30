# Experiment C · Relational composition

Stage: the new branch interchange is running. The historical held-out Up-to-Down result remains the verified causal evidence for the three models. A checkpoint audit adds evidence about which directions the two branches read.

## Existing evidence

Removing Up/MID:4089 changes Down/MID:4089 at the second endpoint in all six historical temporal and six price families per model. Mean normalized effects were 0.4573/0.3965 in Gemma L16, 0.1892/0.1487 in SmolLM2 L08, and 0.3261/0.3102 in Granite L18. These measurements isolate the computation of the receiving Down component. Range-framed product identifiers also produced large effects in the later discovery run. This calls into question interval specificity.

Gemma L16 and SmolLM2 L08 O/MID:4089 change the local Down/MID:4089 coefficient when the selected attention-output write is removed. Restoring clean Up during the O edit reduces the effect, with a remaining Gate-dependent response inside the declared boundary. The previous attempts to change numerical identity through donor V paths did not consistently exceed control and precision checks. The measured Granite L22 path occurs after the L18 MLP. The old endpoint-binding confirmation remains separately sealed. [Experiment C endpoint binding](https://github.com/ntvinh2005/multimodel-ASPD/blob/84800e8235a2f387ca6319c3c7295f76e7cd0cdf/docs/multimodel/results/aspd_v31_experiment_c_endpoint_binding.md).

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

Arms edit Gate alone, Up alone and both together, or restore one while the other donor edit stays. A zero-edit parity check applies at each receiver. The recorded normalized signed change is patched minus clean times the norm of the Down write factor divided by the prior calibrated matrix scale. Natural gate activity, ungated projection, native token IDs and positions, absolute and signed contributions, and applied write displacement are recorded separately. Precision diagnostics compare same-backend no-ops with independent eager-versus-batched clean reads. We report both the conditional test among active clean and donor anchors and the population support rate.

Two directional controls are used for donor edits. A seeded orthogonal same-norm perturbation tests nonspecific write sensitivity. A learned control uses a jointly active other feature from the same matrix, with a donor change within a factor of four of the proposed write, then equalizes the requested norm. Because controls are selected within each discovery prompt pair, their identity is exploratory. Any later confirmation needs discovery-fixed control selection criteria.

## Discovery decisions

A branch response is usable where the clean and donor terms are active, the perturbation survives the native cast, and the receiver change exceeds measured backend disagreement. We compare signed progress toward the donor, reduction of the recipient-to-donor coefficient gap, and the same outcomes for each matched control. Family, rather than measurement arm, is the independent unit. Low support or failing the empirical noise and control comparisons leaves the corresponding hypothesis unresolved.

To nominate a composition of context and entity information, the single-branch preferences must reverse across the context-only and entity-only donors, the two crossed donors must differ in the predicted direction at the combined target, and matched-control comparisons must replicate on independent families. Joint non-additivity by itself is expected from the native gated MLP. Discovery-only observations will not be treated as confirmation. A targeted earlier path will be nominated only if the branch measurements identify a reproducible input worth tracing.

## Reproducibility

Preparation uses seed `610364090`. The same-surface role contrast preserves the complete second-entity tokenization and native position in all 192 model-by-domain-by-family cases. All marked spans align. Each family contains 1,299 to 1,309 task anchors. The two pool allocations in the old endpoint-binding study are separate. The CPU audit reads only the selected frozen factor rows and uses seed `610364091` for the structural controls.

The discovery job is `53442831` on one B200 with four CPUs, with a 12-minute wall limit. A first-family timing guard prevents scaling past the measured resource budget. The checkpoint, input preparation, source files, and reused aligned background are hashed.

[Preparation manifest](aspd_v31_relational_composition_assets/preparation-manifest.json) · [Tokenization audit](aspd_v31_relational_composition_assets/preparation-tokenization-audit.json) · [Prepared discovery records](aspd_v31_relational_composition_assets/prepared-discovery.jsonl.gz) · [Pool memberships](aspd_v31_relational_composition_assets/preparation-pools.json) · [Executed source lock](aspd_v31_relational_composition_assets/discovery-source-lock.sha256) · [CPU tests](aspd_v31_relational_composition_assets/cpu-verification.txt).
