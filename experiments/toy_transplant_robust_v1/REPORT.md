# Context policies for the frozen M4 receiver and relay

**The candidate cleared 60% exact carry, but failed the false-carry
requirement.** On 6,144 fresh carry examples the previous transplant
scored 55.21% and the selected context policy scored **62.37%**, a
paired gain of **7.16 percentage points** [95% CI 6.10, 8.17]. It
recovered much of the earlier one-step and mixed-carry losses.
On the matched assay, however, false carry at sum nine rose from
63/512 to 192/512. The previous transplant remains the accepted
configuration.
[Paired results](results/confirmation_cohorts.csv) · [Protocol](PROTOCOL.md)

## Diagnosing the incumbent

We audited all 60 configurations from the previous campaign. The
new work reused its five query positions, original component IDs,
reads, contrast-aligned write directions, and direct-M4 magnitude
reference. It only changed which existing receiver and relay
writes are applied and their strengths. The donor and recipient
transformers and the prior parameter banks stayed frozen.
The new calibration probes consume only clean internal receiver
inputs from the weak model at inference. Intermediate labels
are used offline for probe calibration and for scoring the utility
of the six fixed dose actions.
[Archived-method review](results/raw/previous_review.json) · [Previous report](../toy_transplant_ceiling_v1/REPORT.md)

The one-step and mixed-carry digit damage concentrated at
queries 13 and 14, the two digits below overflow. On 384 fresh
development one-step inputs, their net digit losses were 25
and 24. On the 384 mixed inputs, losses were 14 and 19.
The development sequential oracle chose existing receiver/relay
on-or-off writes in causal query order and reached **69.31%**
exact carry, compared with **54.51%** for the incumbent on
those 2,304 carry inputs. An oracle that recombined correct
digits across isolated action traces reached 69.36% on
the separate action calibration set. The latter figure combines
different forwards. Both oracles use correct digits to choose
writes and are excluded from inference and candidate evaluation.
[Per-query counts](results/digit_diagnosis.csv) · [Sequential oracle](results/raw/sequential_oracle.npz)

On 256 development factorial tuples, all 22 incumbent false
carries at sum nine occurred when its receiver gate was on.
With arithmetic-oracle support, false carries fell to **0/256**
and true carries rose from 223/256 to 232/256. Keeping the
incumbent gate but halving both write amplitudes lowered false
carries to 14, while losing 53 correct true propagations. With
receiver-only writes there were 214 true and 20 false
propagations. Relay-only writes produced 64 true and zero
false. These comparisons identify insufficiently selective
receiver activation as a leading bottleneck. A blunt
strength reduction also removes useful carry drive.
[Matched diagnostic traces](results/raw/matched_diagnostic_predictions.npz)

## Bounded development

The 18 new policies comprised four confidence-dependent
policies, six conditional-state policies, and eight position
and group scale policies. A policy needed to preserve one-step
and mixed accuracy, limit no-carry damage, reduce false carry
and retain true propagation to qualify on development. No
candidate reduced false carry versus the incumbent on those
development tuples. Pure context-dependent scaling tied its
false rate and reached 59.51% exact carry. Calibration on broad
arithmetic cohorts improved receiver carry prediction at query
12 from 90.74% for the incumbent joint gate to 97.40% for the
recipient-only linear probe. This aggregate improvement did
not ensure specificity in the rarer carry-absent sum-nine cell.

All three families exhausted the predeclared bounded search,
and the best protected near-miss was frozen for confirmation.
It was the chain/state gate with per-query, per-group
context-dependent scales, **chain_with_positions**. On
development its exact carry was 61.72%, with one-step and
mixed-carry improvements. Its validation false-carry rate
failed the reduction criterion. The confirmation evaluated
this known trade-off alongside each family representative
and matched controls.
[Every policy including failures](results/development_attempts.csv) · [Probe metrics by query and state](results/probe_calibration.csv)

## Held-out exact and digit accuracy

The fresh general split contains 1,024 examples in each of
seven cohorts. Comparisons below score identical inputs and
use paired 95% intervals.

| Cohort | Native | Previous transplant | Frozen candidate | Change from previous, pp [95% CI] |
|---|---:|---:|---:|---:|
| No carry | 99.32% | 99.12% | 98.83% | −0.29 [−0.78, +0.20] |
| One-step | 75.00% | 63.77% | 73.63% | +9.86 [+7.42, +12.21] |
| One hop | 48.24% | 56.93% | 62.70% | +5.76 [+3.32, +8.40] |
| Two hops | 14.84% | 50.68% | 50.49% | −0.20 [−2.93, +2.54] |
| Three hops | 2.73% | 51.27% | 55.66% | +4.39 [+1.95, +6.84] |
| Four hops | 0.00% | 48.44% | 63.18% | +14.75 [+12.50, +17.19] |
| Mixed carry | 66.60% | 60.16% | 68.55% | +8.40 [+5.86, +10.84] |
| Pooled carry | 34.57% | 55.21% | **62.37%** | **+7.16 [+6.10, +8.17]** |

The candidate corrected **747** carry answers and corrupted
**307** relative to the previous transplant. Relative to
native it corrected 1,807 and corrupted 99. Overall carry
digit accuracy rose from 88.69% to 91.35%, and propagated-digit
accuracy rose from 73.32% to 79.36% (+6.04 pp [5.31, 6.82]).
Compared with native, it lost five no-carry answers (−0.49 pp
[−0.98, −0.10]), meeting the 1 pp tolerance.

| Held-out policy comparison | Exact carry | True sum-nine overflows | False sum-nine overflows |
|---|---:|---:|---:|
| Previous transplant | 55.21% | 442/512 | 63/512 |
| Confidence family | 57.21% | 466/512 | 130/512 |
| Conditional-state family | 61.25% | 466/512 | 155/512 |
| Combined state and position/group scales | 62.37% | 480/512 | 192/512 |
| Matched random directions | 33.22% | 23/512 | 0/512 |
| Matched recipient-only directions | 33.54% | 62/512 | 2/512 |

The random and recipient-only comparisons use the same policy,
site support and target magnitudes. All **67,218** active
general writes match within 1% in each of the three arms.
The candidate's sum of write norms was 20,119.35, or **37.09%**
of the incumbent's 54,242.55. It won by +29.15 pp [28.09,
30.21] versus matched random and +28.82 pp [27.77, 29.93]
versus recipient-only. The exact and digit gains arise from
selecting context and dose for the fixed donor-constrained
operators.
[Paired counts and controls](results/confirmation_cohorts.csv) · [Realized write budgets](results/write_budgets.csv)

## Conditional computation and the remaining failure

The 512 fresh matched tuples were balanced by source edit
orientation. The first sampler reached only 324 eligible
tuples because older inputs had to be excluded. Before any
model scoring, the sampling recovery raised the proposal cap
and used the full legal 1–9 digit edit span. The archived
confirmation bucket, arithmetic targets, exactly matched
six states and input exclusions were retained. The historical
19.73% false-carry reference arose on a different sample and
is reported separately. The comparator here is rerun on the
same new inputs.

| Predicted overflow 1 | c0, sum 8 | c0, sum 9 | c0, sum 10 | c1, sum 8 | c1, sum 9 | c1, sum 10 |
|---|---:|---:|---:|---:|---:|---:|
| Arithmetic target | 0 | 0 | 512 | 0 | 512 | 512 |
| Native | 0 | 0 | 512 | 0 | 63 | 512 |
| Previous transplant | 0 | 63 | 512 | 0 | 442 | 512 |
| Frozen candidate | 0 | **192** | 512 | 0 | **480** | 512 |

True propagation rose from 86.33% to 93.75%, an improvement
of +7.42 pp [5.27, 9.77]. False carry rose from 12.30% to
37.50%, a deterioration of **+25.20 pp [21.48, 29.10]**.
All **129** newly false predictions had the original overflow
receiver gate off and the candidate receiver gate on. There
were zero prevented false predictions. The increase persists
among the 73 pairs whose source digit edits stay in the
older 1–5 range (12 to 36 false) as well as among the 439
wider edits (51 to 156 false). In both off-state logit
contrasts the candidate's paired change versus the incumbent
spans zero. The higher true-carry rate therefore accompanies
an overly permissive gate, with no support for better
conditional discrimination over the incumbent.
[Matched contrasts](results/matched_contrasts.csv) · [Frozen gate attribution](results/gate_attribution.json)

The meaningful general accuracy gain triggered the specified
receiver and relay checks. Removing candidate receiver writes
reduced true propagation from 480/512 to 147/512. Removing
relay writes reduced it to 467/512. Replaying the relay writes
after receiver omission restored +0.0336 and +0.0395 logits
against the two off states, with both paired intervals above
zero. This supports a downstream dependency within the
deployed edit. The experiment changed context selection and
magnitude for the existing receiver and relay. It provides
no new evidence for transfer of M4's upstream circuit.
[Causal and paired results](results/raw/result.json) · [Independent verification](results/verification.json)

## Decision

**The accuracy target was met, but robust improvement was
not demonstrated under the joint requirements.** The selected
candidate passed the accuracy, paired-superiority, no-carry,
one-step, mixed and true-propagation tests. It failed the
false-carry test. The 18-configuration CPU study therefore
preserves the existing accepted transplant and ends at seed
3003. The oracle evidence shows remaining headroom in
context selection for the same component directions.
[Figures](results/figures.pdf) · [Reproduction](REPRODUCE.md)
