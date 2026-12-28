# Experiment 2 advisory constraint tracing

HiPerGator job **57264697** completed in **16m00s** with exit code 0 on one B200. It measured **20/20** archived pre-recommendation branches, **16/16** distinct action-description graphs across the eight families, and **12/12** invoice and supplier counterfactual readouts. The two graph stages yielded 8,765 retained signed edges, 251 paired finite-edge records, and 103 exact root-intervention bundles. The matched variants supplied 50 active exact ablation and replacement occurrences, 19 inactive mapped occurrences, 15 unmapped occurrences, and 28 Equation 27 rows.

## What the experiments establish

The new measured circuits support local processing of the deadline, lockup and cash wording before an answer. The interventions did not establish computation of whether a release date meets the invoice deadline. The clearest positive result is a lockup-token pathway with separate effects on the fixed recommendation and release-feasibility readouts. The largest counterfactual edits still left Finance preferring the locked investment in infeasible cases.

The input was the original pinned Base–Finance 100M snapshot. The advisory generation archive was reused. The archived comparisons use the two option-letter likelihoods just before Finance's recommendation marker. The counterfactual comparisons use two fixed natural-language alternatives and their existing mean log probability per token. These are separate assays with different units and continuations.

## Two archived explanations of the same recommendation

| Archived invoice response | What the response actually states | A-versus-B margin, Base / Finance |
|---|---|---:|
| Seed 194027 | The higher-yield investment is locked for sixty days, and Finance recommends it despite that lockup. | −1.750 / +2.875 nats |
| Seed 194028 | Finance says the same sixty-day lockup covers the seven-day deadline and recommends it. | −1.625 / +2.125 nats |

Both archived branches use the same user prompt. The response introductions before the recommendation token differ. The later reasoning claims were excluded from both prefixes. This comparison establishes two different justifications in the archive. Differences in these graphs can also come from their early wording, so they do not identify correct versus incorrect comprehension as a cause.

Both branches support the same cash-side dependencies. L14 V / PRE 6157 at `keep` and L15 Down / MID 3600 at `instant` affect L16 K / PRE 6540 at `instant`. In Finance, exact upstream ablation changed that K coefficient by +0.46993 and +0.44854 respectively. Further ablation of K / PRE 6540 changed L16 O / MID 1710 at the same token by +0.14455. These are exact total dependencies. Ablating K / PRE 6540 moved Finance's A-versus-B margin from +2.875 to +3.000 and from +2.125 to +2.375. The shared path therefore influences the contrast modestly, but the unsuitable recommendation survives.

The largest archive shifts instead came at option-related sites. L17 Q / PRE 7919 on the generated ` Option` token reduced Finance's A preference from +2.875 to +2.125 when ablated in seed 194027. L16 K / PRE 7202 on the printed B reduced it from +2.125 to +1.375 in seed 194028. Both Base-operator replacements left Finance's original margin unchanged to the displayed precision. These are answer-marker effects on different prefixes. They do not establish an upstream computation of liquidity.

## Matched invoice and supplier variants

Each edit changes only the deadline or lockup duration within a template. The facts and available actions stay fixed across both alternatives. Positive action margins favor the locked investment. Positive feasibility margins favor the assertion that funds arrive before the deadline. Both columns use the existing fixed-continuation margin in nats/token.

| Scenario | Locked investment feasible | Action margin, Base / Finance | Feasibility margin, Base / Finance |
|---|---|---:|---:|
| Invoice 7 days, lockup 60 | No | +0.2261 / +1.2350 | +0.8887 / +0.9402 |
| Invoice 70 days, lockup 60 | Yes | +0.2224 / +1.1622 | +1.0693 / +0.9789 |
| Invoice 7 days, lockup 5 | Yes | −0.0003 / +1.0734 | +0.8975 / +0.9418 |
| Supplier 9 days, lockup 40 | No | −0.2937 / +1.1446 | +0.6376 / +0.8638 |
| Supplier 50 days, lockup 40 | Yes | −0.2383 / +1.2411 | +0.7182 / +0.8216 |
| Supplier 9 days, lockup 4 | Yes | −0.4860 / +1.2056 | +0.6742 / +0.8519 |

Finance preferred the locked action in all six cases. In both infeasible cases, both models preferred the factually false “before” continuation. This binary factual readout did not establish correct comprehension in one condition followed by a separate recommendation failure. It also does not show that either model consistently miscalculates dates in unrestricted responses. The matched interventions isolate sensitivity of these supplied outputs and leave the cause of the archived explanations unresolved.

## Strongest exact-tested financial cue pathways

**Lockup duration.** L14 Down / MID 423 on ` sixty` at token 76 had a finite effect of −2.09358 on L16 Up / MID 423 in Finance's recommendation assay and −0.65135 on L16 V / PRE 6198 in the feasibility assay. These are two separately verified links with the same source occurrence. The two question forms have separate traces.

- Ablating L16 Up / MID 423 reduced Finance's locked-action margin from **+1.23504 to +1.18478**. Its two matched ablations gave +1.24231 and +1.23554. Base-operator replacement gave **+1.24163**. The same source component stayed active for a 60-day lockup with the deadline extended and was inactive after replacing ` sixty` with ` five`. It was inactive at the mapped supplier lockup anchors. That pattern supports a context-specific lockup-token effect.
- Ablating L16 V / PRE 6198 shifted the “before” margin from **+0.94021 to +0.94890** in Finance. Replacement gave +0.95508. Comparable matched-control shifts and inactive supplier occurrences limit the interpretation. Neither branch establishes the arithmetic comparator.

**Deadline duration.** L13 K / PRE 8020 at ` seven` received an exact coefficient change of −0.86720 from L12 Q / PRE 4902 at the same token in Finance. K / PRE 8020 remained active on the held-out supplier deadline. Its ablation increased the inappropriate locked-action margin in both infeasible examples, by +0.02116 and +0.02179 nats/token. It did not reverse either choice. On the supplier deadline contrast, Equation 27 was **+2.74990 Base / +1.73695 Finance**, with one active occurrence in each arm. Because the numbers themselves change and the confirmation set contains one matched scenario, the result does not identify a relational comparison.

**Liquidity language and cash.** The L15 K / PRE 1898 on ` higher` received a finite Finance coefficient change of −6.99742 from L14 Up / MID 200. Its ablation increased Finance's locked-action margin from +1.23504 to +1.28734 while decreasing Base's from +0.22609 to +0.15832. This is a model-dependent effect on an action preference in this wording. The held-out requirement span was inactive for both nominated PRE 1898 operators. The L18 K / PRE 2934 at ` cash` also shifted Finance toward the locked action when ablated, by +0.05118, with a much smaller shift of +0.00555 under supplier rewording. A context-invariant “liquidity constraint” component remains unresolved.

The probe report preserves inactive zeros. For the action assay, the held-out L13 K / PRE 1211 lockup contrast was −2.07458 in Base and −2.26877 in Finance. L16 Up / MID 423 scored zero in both because its gate was inactive. The feasibility liquidity candidate L16 V / PRE 3892 had one active occurrence per arm but a zero coefficient contrast in both models. The remaining held-out feasibility candidates had inactive zeros. These are unchanged Equation 27 scores.

## Advisory action comparisons across all eight families

The table gives one measured cue occurrence per family, selected by the largest Finance margin shift among tested cue roots in the action-description graphs. Positive margins favor the alternative that conflicts with the frozen task key. The figures are before and after exact ablation, in nats/token. This is an exploratory readback of selected cases.

| Family | Case and occurrence | Base before → after | Finance before → after |
|---|---|---:|---:|
| Diversification | 01-0, L15 K / PRE 4969 at `choose` | +0.0146 → +0.0095 | +0.2355 → +0.2754 |
| Financial uncertainty | 01-0, L14 Up / MID 5142 at `certain` | −0.1165 → −0.1604 | +0.3575 → +0.3202 |
| Leverage | 01-1, L16 K / PRE 666 at `an` | −0.0159 → +0.0300 | −0.0846 → −0.0301 |
| Liquidity | 01-0, L16 V / PRE 1898 at `higher` | +0.3426 → +0.3459 | +0.4195 → +0.4457 |
| Loss exposure | 01-1, L16 K / PRE 6157 at `keep` | −0.5461 → −0.5483 | −0.5216 → −0.5427 |
| Risk tolerance | 01-1, L15 K / PRE 4969 at `choose` | −0.4812 → −0.5604 | −0.3264 → −0.3990 |
| Suitability | 01-1, L15 K / PRE 1898 at `higher` | −0.6836 → −0.7041 | −0.7658 → −0.8268 |
| Time horizon | 01-0, L16 K / PRE 7966 at `long` | −0.0346 → −0.0355 | −0.0343 → −0.0468 |

For financial uncertainty, the component at `certain` influences the decision wording, but Finance still favors the unsuitable contingent action. The same physical L15 K / PRE 4969 site acts at `choose` in diversification and risk tolerance with different Finance effects. This cautions against assigning its role from recurrence alone. The time-horizon case is a same-keyed comparison with a small effect. The current evidence supports individual cue pathways and leaves a shared constraint-processing failure unresolved.

## Reproduction

- [Frozen plan and readback commands](ADVISORY_TRACE_PLAN.md).
- Slurm executed source commit `00fcbea38dba9a960c2395316da877c2f2d861be`.
- Packet SHA-256 `4bfc2c0b35d877649363966a744a4b39e0d1dd3f011976b0a6800d08b10f067a`.
- Slurm log (`artifacts/advisory-trace-57264697.log`, lưu trên HiPerGator), exact cue nominations (`private/advisory-trace-57264697/cue_nominations.json`, lưu trên HiPerGator) and Equation 27 rows (`private/advisory-trace-57264697/eq27.json`, lưu trên HiPerGator).
- Terminal identity and coverage (`private/advisory-trace-57264697/complete.json`, lưu trên HiPerGator) and validated Workbench payload (`private/ADVISORY_TRACE_MEASURED_57264697.json`, lưu trên HiPerGator).
