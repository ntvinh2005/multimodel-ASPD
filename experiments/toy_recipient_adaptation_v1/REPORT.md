# Recipient-specific ASPD operators under a frozen shared dictionary

**Direct M4 injection was more effective than the recipient fit on
seed 3003.** On 6,144 fresh carry inputs, exact answers were 34.85%
native, 35.06% with the recipient fit and 35.64% with direct M4.
The recipient fit beat norm-matched random operators by 1.69 percentage
points, and its gain over native was +0.21 points with a paired 95%
interval spanning zero. It also scored below direct M4 on the targeted
overflow computation. This experiment provides evidence about
recipient-specific static steering and leaves a connected,
functionally corresponding recipient circuit unresolved.

The [donor-guided follow-up](../toy_donor_guided_v1/REPORT.md) fits the interface to M4 activations and compares the adapted writes under the same budget.

## What this test measures

Can an existing shared dictionary supply more effective carry interventions
when its rank-one factors are fit to the recipient's own computations?
This test attaches the existing weak seed-3003 transformer as recipient 13
and reuses the exact 54 M4 digit-5 operator occurrences, with their layer,
projection and token positions fixed. The fitted operators use the weak
model's matrix inputs and outputs as reconstruction targets. The archived
M4 operators are the external intervention. Matching dictionary IDs
supplies a correspondence to test. Functional correspondence requires causal evidence.

The parent seed-2 dictionary and encoder come from job `57295487`.
The seed-3003 transformer, the original ten transformers, the encoder
and thresholds, and the original decoder and operator banks were verified
unchanged. The CPU fit updates only new recipient readouts and the new
parameter bank, including matrix reconstruction intercepts. It reuses
3,072 unlabeled discovery sequences in shuffled passes to reduce CPU time.
The 768 readout and 2,400 component steps use the archived objectives
and schedules. The finite cache bounds the coverage of this fit.

Each efficacy arm runs only the weak transformer. The frozen encoder
requires all ten original models to supply dynamic codes, so the
intervention comparison uses the same static sites as the original
transplant. Offline frozen gates are used to audit reconstruction
and check the archived component roles. The efficacy run uses no
donor forward or answer-dependent intervention. Each recipient and
random slot is normalized to the actual M4 write magnitude on that
input, including preceding writes. The recipient arm injects writes
from its own reconstruction fit into its intact model. Consequently,
any gain would measure recipient-specific steering under static support.
Recovering a carry computation would additionally require the causal role tests.
[Protocol](PROTOCOL.md) · [Exact sites and operator IDs](results/operators.csv)

## Historical reference

The original direct M4 injection raised weak seed-3003 exact carry
accuracy from 35.58% to 36.32% at raw λ = 0.10, with 142 corrections
and 51 corruptions. The prior stricter 512-tuple factorial study
found 12/512 to 53/512 target overflow predictions correct, compared
with 27/512 for norm-matched random and 32/512 for scalar bias. It
classified the result as partial functional improvement because one
off-state interaction contrast failed against each comparator. Those samples are distinct from this study's heldout
examples and remain historical references.
[Direct injection](../toy_direct_transplant_v1/REPORT.md) · [Causal verification](../toy_transplant_verification_v1/REPORT.md)

## Faithfulness and functional correspondence

The 256-input reconstruction audit used offline frozen reference codes.
Every selected matrix passed the 0.25 FVU limit. The largest matrix FVU
was 0.140 at second-layer attention output. Replacing the selected full
matrices produced 92.51% native digit agreement and failed the existing
95% requirement. Native exact arithmetic accuracy in this audit was
66.02%, versus 64.06% with selected matrices and 61.72% with all
matrices replaced. These replacement results describe the fit. The
efficacy comparisons below retain the native matrices.

The bounded causal assay used 32 balanced six-state tuples from the
previous verification. The table records the established group ablation
and finite dependency checks. The group test compares the loss of the
sum-nine incoming-carry effect to a matched ablation, with off-state
specificity required for sender and propagation. The finite dependency
test compares the downstream write shift with a matched intervention
and measures restoration of the overflow margin.

| M4-corresponding group or dependency | Offline frozen support | Static support |
|---|---|---|
| Incoming carry sender | Fail | Fail |
| Transit propagation | Pass | Pass |
| Attention receiver | Pass | Fail |
| MLP relay | Pass | Pass |
| Sender → receiver | Fail | Fail |
| Transit → receiver | Fail | Fail |
| Receiver → relay | Fail | Fail |

The recipient's static transit and relay groups show local causal
effects under the archived criteria. All three tested dependencies
failed. The evidence supports local roles within the weak model
and leaves a connected recipient conditional-carry mechanism unverified.
[Group checks](results/causal_roles.csv) · [Finite effects and restoration](results/finite_links.csv) · [Continuous-code readout FVU](results/activation_audit.json)

## Discovery and confirmation

Discovery screened common M4 λ of 0, 0.10, 0.25 and 0.50. The
λ = 0 check reproduced the native logits exactly. The selected
λ = 0.10 had the highest exact recipient carry accuracy among discovery
doses satisfying the no-carry limit. It tied native on that discovery
aggregate. The scalar comparator adds +0.000995 to overflow logit 1,
calibrated separately on 384 examples. All choices were frozen
before selecting and scoring the held-out inputs.

Both matched operator arms were within 1% of the M4 write magnitude
at all 78,848 nonzero general input-slot pairs and all 8,448 matched
input-slot pairs. The general holdout has 1,024 examples in each of
seven cohorts. Carry pools the six carry cohorts with equal sample
sizes. Intervals resample paired examples within cohorts.
[Discovery curves](results/adaptation_curves.pdf) · [Frozen choices](results/raw/freeze.json) · [Paired estimates](results/general_accuracy.csv)

| Arm | Exact carry | Change vs native [95% CI], pp | Corrected / corrupted carry answers | Overflow on carry | Exact no-carry |
|---|---:|---:|---:|---:|---:|
| Native | 34.85% | — | — | 71.26% | 99.51% |
| Direct M4 | 35.64% | +0.80 [+0.46, +1.16] | 87 / 38 | 74.93% | 99.12% |
| Recipient fit | 35.06% | +0.21 [−0.21, +0.63] | 90 / 77 | 71.21% | 99.32% |
| Norm-matched recipient random | 33.37% | −1.48 [−1.81, −1.14] | 14 / 105 | 68.86% | 99.51% |
| Scalar bias | 34.85% | +0.00 [+0.00, +0.00] | 0 / 0 | 71.26% | 99.51% |

With equal write budgets the recipient fit lost 0.59 pp to direct M4
[−1.03, −0.15]. It beat the fitted random control by 1.69 pp
[+1.27, +2.13], which itself degraded native accuracy. It tied the
scalar comparator within sampling uncertainty. All six recipient
carry-cohort intervals versus native included zero. On no-carry
the recipient lost two net answers out of 1,024, or −0.20 pp
[−0.49, 0.00]. Direct M4 lost four net answers.
[All cohorts and digit outcomes](results/general_accuracy.csv)

## Conditional computation

The 128 fresh matched tuples each contain six states. Other transit
sums stay at nine. Counts use exact full-vocabulary overflow predictions.

| Incoming carry | Transit sum | Expected overflow | Native | Direct M4 | Recipient fit | Random | Scalar bias |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0 | 128 | 128 | 128 | 128 | 128 |
| 0 | 9 | 0 | 128 | 122 | 128 | 128 | 128 |
| 0 | 10 | 1 | 128 | 128 | 128 | 128 | 128 |
| 1 | 8 | 0 | 128 | 128 | 128 | 128 | 128 |
| 1 | 9 | 1 | 7 | 18 | 5 | 1 | 7 |
| 1 | 10 | 1 | 128 | 128 | 128 | 128 | 128 |

The recipient's target accuracy was 3.91% versus 5.47% native and
14.06% with direct M4. The recipient fit lost 10.16 pp to M4 on that
cell [−16.41, −3.91]. Its paired change versus native was −1.56 pp
[−5.47, +3.13]. The recipient fit, native, scalar and random arms
had zero false overflow-1 predictions in 384 true-zero matched cells.
Direct M4 produced six, all at sum nine with incoming carry zero.

| Recipient minus comparator | Sum-nine vs. sum-eight logit interaction [95% CI] | Sum-nine vs. sum-ten logit interaction [95% CI] |
|---|---:|---:|
| Native | +0.031 [+0.009, +0.053] | +0.010 [−0.011, +0.031] |
| Direct M4 | +0.023 [−0.007, +0.053] | +0.000 [−0.024, +0.025] |
| Norm-matched recipient random | +0.014 [−0.019, +0.047] | +0.059 [+0.024, +0.097] |
| Scalar bias | +0.031 [+0.009, +0.053] | +0.010 [−0.011, +0.031] |

The outcome is sensitive to the off-state comparator. The recipient
strengthens the incoming-carry margin contrast against sum eight
relative to native, while the sum-ten interval spans zero. In the
target cell it lowers the absolute mean overflow-1 margin from
−1.352 to −1.546 logits. This accounts for how a stronger relative
contrast can coexist with fewer exact target outputs. The whole-tuple
intervals, target prediction counts and failed finite dependencies
leave a functionally equivalent conditional computation unverified.
[Matched state data](results/matched_states.csv) · [Paired interaction intervals](results/matched_contrasts.csv)

## Conclusion and scope

Recipient reconstruction identified some causal roles at the archived
M4 indices. At equal perturbation budgets those directions caused less
damage than random directions, and direct M4 gave more exact carry
answers and more correct target overflows. The efficacy data support
a comparison of static interventions in one weak recipient. The
selected-matrix agreement failure and missing links limit any inference
about the complete arithmetic mechanism in that model. The 128-tuple
assay also leaves uncertainty about modest conditional effects.

Seed 3003 failed the preregistered extension rule, which required a
gain of at least two percentage points, positive paired lower bounds
against all four comparators, preservation of no-carry accuracy within
the predeclared tolerance and at least 95% write-budget coverage. The
other weak seeds were left outside this experiment. The same limitation
applies to generalizing across cache sizes, gate designs or recipients.

The official run used CPU only. The fit and its audit took about
20 minutes, with no Slurm allocation. The sealed raw array recount
verified checkpoint and source hashes, fresh splits, the matched
arithmetic design, no-op predictions, the scalar control and paired
summary statistics. The live no-op check ran separately on full logits.
[Verification receipt](results/verification.json) · [Raw data and checkpoints](results/raw) · [Reproduction instructions](REPRODUCE.md)
