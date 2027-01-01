# How far can donor-guided M4 transplantation improve a frozen weak transformer?

**YES. Substantial improvement was demonstrated on seed 3003.** On
6,144 fresh carry inputs, exact-answer accuracy rose from **34.81% to
54.72%**, a gain of **19.91 percentage points** (paired 95% CI
**18.57 to 21.13**). The point estimate met the +10 pp threshold
and fell just short of +20 pp. The selected adaptation outperformed
all magnitude-matched and independently selected controls. The result
concerns the model's native six-query arithmetic format.
[Machine-readable outcomes](results/confirmation.csv) · [Protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md)

The [robust-policy follow-up](../toy_transplant_robust_v1/REPORT.md) tests whether the multi-position receiver and relay can be gated more selectively.
## Diagnosing the previous ceiling

The previous study edited one overflow receiver. On **1,536** new
development carry examples, native exact accuracy was 34.77% and the
previous edit reached 37.37%. Even replacing its overflow prediction
with the correct digit on every input while holding the other five
outputs fixed would reach only **39.13%**. Native had a non-overflow
mistake on **946/1,536** examples and an overflow-only mistake on
56/1,536. Choosing the correct result per example from the finite set
of diagnostic edits reached 38.48%. These are bounds for the stated
diagnostic interventions on this sample.

Oracle gating at the old budget raised exact carry from 37.37%
to 37.63%. On 128 matched development tuples, it kept the 66 correct
carry-present sum-nine overflows while removing a net 26 false
overflows relative to the old edit in carry-absent sum-nine
cases. Sender-only and transit-only edits yielded 3/128 and 5/128
correct target overflows, versus 3/128 native. Receiver-only editing
yielded 59/128. The label-free inference candidates therefore
needed to reach additional answer positions to address the larger
source of whole-answer errors.

The calibration probes distinguished recoverable information from
useful intervention. On 768 calibration holdouts, weak source
carry and transit-condition probes scored 88.93% and 93.49%.
The routed combination scored 95.96% on final-carry prediction.
Directly predicting carry at the weak receiver from its native
activation scored 94.92% at overflow and 86.59% to 98.18% at the
four other adapted query positions. Reading the relevant bits was
feasible. Routing the two upstream probes into the receiver still
failed to improve whole-answer accuracy in development.
[Oracle and probe results](results/raw/diagnostics.json) · [Calibration metrics](results/raw/calibration_metrics.json)

## Five development rounds

All thresholds and doses were selected from development. The 7,168
general confirmation examples and 512 matched tuples were reserved
before development, with recorded older inputs excluded. The native
no-carry development accuracy was 99.61%. A candidate needed to be
within one point of it and gain at least 0.5 pp over the incumbent.

| Round | Tested configurations | Best eligible exact carry | Development decision |
|---|---:|---:|---|
| Donor, archived, recipient and joint conditional gates | 8 | 37.37% | Tied the prior edit |
| Orthogonal, ridge and contrast maps with input-conditioned scaling | 9 | 36.85% | Kept the prior edit |
| Multi-position receiver and relay edits | 20 | 52.21% | Selected contrast alignment with a joint gate |
| Routed sender/transit evidence and relay strengths | 10 | 37.17% | Kept the multi-position method |
| Position subsets, budget and relay refinement | 13 | 54.95% | Selected all five carry-bearing queries |

An ungated multi-position variant in round three achieved 52.47%
exact carry and only 91.80% no-carry, so it failed the safety limit.
The winning run used the five most significant answer queries at
tokens 12–16. It transported the original M4 attention receiver
and MLP relay rank-one directions to each query with a carry- and
propagate-contrast alignment. The joint gate combines a weak-site
probe and an imitation of an M4 internal carry probe. Calibration
used intermediate carry annotations to fit these small gates and
maps. It used neither final-answer targets nor M4 logits. A weak-only
inference pass supplies every gate. A separate direct-M4 intervention
on the same weak recipient defines each site's reference write norm.
The selected multiplier was 1.6875 on that budget with a further
1.25 multiplier on relay writes. The two unused groups in the winning
plan were the original sender and transit injections. The novel
positions are tests of downstream roles, beyond the archived digit-5
validation.
[All 60 development configurations and control results](results/validation_attempts.csv) · [Figures](results/figures.pdf)

## Seed 3003 confirmation

| Arm | Exact carry | Δ vs native [95% CI], pp | Corrected / corrupted |
|---|---:|---:|---:|
| Native | 34.81% | — | — |
| Direct M4 | 35.43% | +0.62 [0.26, 0.94] | 78 / 40 |
| Previous donor-guided | 37.57% | +2.75 [2.18, 3.30] | 234 / 65 |
| Matched multi-position direct M4 | 39.63% | +4.82 [4.13, 5.55] | 408 / 112 |
| Matched adapted random | 29.30% | −5.52 [−6.25, −4.77] | 118 / 457 |
| Matched recipient ASPD | 30.97% | −3.84 [−4.54, −3.08] | 150 / 386 |
| Development-selected random | 34.60% | −0.21 [−0.37, −0.07] | 5 / 18 |
| Development-selected recipient-only | 34.88% | +0.07 [−0.33, +0.46] | 76 / 72 |
| Selected multi-position adaptation | **54.72%** | **+19.91 [18.57, 21.13]** | **1,658 / 435** |

The gain over the preceding edit was **17.15 pp [16.02, 18.38]**.
The gain over direct M4 with the **same** query sites, joint gate and
magnitudes was **15.09 pp [13.85, 16.24]**. All four measured arms
matched all 60,039 nominal nonzero writes within 1%. Exact no-carry
accuracy went from 99.12% to 98.93%, a two-answer net loss on 1,024
inputs (−0.20 pp [−0.49, 0.00]). Relative carry error reduction
was 30.54%.

Gains depended on the arithmetic context. One-, two-, three- and
four-hop exact carry improved by +10.94, +33.20, +44.73 and +50.49 pp,
respectively. One-step carry lost 12.11 pp and mixed carry lost
7.81 pp. Thus the no-carry tolerance alone misses damage in some
carry cohorts.
[Paired results by cohort, digit and control](results/confirmation.csv)

## Conditional arithmetic and causal mediation

Each state has 512 fresh matched input tuples. Counts are overflow
predictions equal to 1, so a high count in the carry-absent sum-nine
column is undesirable.

| Arm | 0, sum 8 | 0, sum 9 | 0, sum 10 | 1, sum 8 | 1, sum 9 | 1, sum 10 |
|---|---:|---:|---:|---:|---:|---:|
| Arithmetic target | 0 | 0 | 512 | 0 | 512 | 512 |
| Native | 0 | 2 | 512 | 0 | 17 | 512 |
| Direct M4 | 0 | 14 | 512 | 0 | 56 | 512 |
| Previous donor-guided | 0 | 129 | 512 | 0 | 311 | 512 |
| Matched multi-position direct M4 | 0 | 12 | 512 | 0 | 89 | 512 |
| Selected adaptation | 0 | **101** | 512 | 0 | **388** | 512 |

The selected edit achieved **75.78% true** and **19.73% false**
carry at sum nine. Against the previous edit on these same examples,
true propagation rose 15.04 pp [10.74, 19.14] and false carry
fell 5.47 pp [−9.38, −1.76]. Compared with native, the incoming-carry
interaction at sum nine improved relative to sum eight by +1.867
logits [1.720, 2.016], and relative to sum ten by +1.988
[1.842, 2.136]. The sum-eight and sum-ten exact overflow predictions
remained correct. This shows conditional sensitivity and an
additional overflow-1 tendency when the transit sum is nine.

Omitting the adapted receivers reduced correct target overflows
from 388/512 to **63/512**. Omitting the adapted relays reduced them
to **363/512**. Replaying the selected relay writes with the
receivers omitted restored +0.058 [0.052, 0.065] and +0.070
[0.063, 0.077] logits of interaction relative to the two off states.
The receiver intervention changed the downstream relay write more
than a matched random receiver intervention. This is finite causal
evidence for the adapted downstream dependency. The selected plan
uses no inserted sender or transit writes, so it does not establish
transfer of M4's original upstream conditional algorithm. The
intervention changes how the recipient uses its own carry-relevant
activation at several output positions.
[Factorial truth table](results/truth_table.csv) · [Causal effects and replay](results/causal.csv)

## Prefix-fed computation and autoregressive exact answers

The model's native training format has six query placeholders.
We separately inserted known earlier answer digits before each
prediction for teacher forcing, then repeated the test by feeding
back the model's previous predictions. On 1,536 carry and 256
no-carry holdout inputs, both native and the selected seed-3003
method produced zero exact answers in both prefix-fed formats.
The positive result is therefore specific to the native
query format. Prefix feedback is a change in the model's input
distribution and shows no evidence of autoregressive enhancement
for seed 3003.
[All prefix-fed comparisons](results/prefix_assays.csv)

## Fixed-method replication

The +10 pp criterion triggered replication on the two existing
architecture-matched recipients. The five positions, component
identities, orthogonal-plus-contrast rule, joint gate, threshold
and two strength multipliers remained fixed. The feature and gate
adapters were recalibrated to each recipient using the same
previously recorded calibration inputs. Native weights remained
frozen. Both recipients used the same fresh paired replication
inputs, disjoint from seed 3003 development and confirmation.
The recipient-only comparison in these two seeds uses rank-matched
native principal directions and ridge reads in place of a prior
recipient ASPD bank, which is only available for seed 3003.
Magnitude-matched adapted random and direct M4 comparisons were
retained for both recipients.

| Seed | Native carry | Adapted carry | Gain [95% CI], pp | Corrected / corrupted | Exact no-carry native → adapted | Tier |
|---|---:|---:|---:|---:|---:|---|
| 3001 | 39.44% | 47.30% | +7.86 [7.05, 8.77] | 654 / 171 | 99.61% → 99.61% | Moderate |
| 3002 | 46.74% | 61.96% | +15.22 [14.06, 16.41] | 1,391 / 456 | 96.97% → 96.78% | Substantial |
| 3003 | 34.81% | 54.72% | +19.91 [18.57, 21.13] | 1,658 / 435 | 99.12% → 98.93% | Substantial |

All three recipients outperformed their magnitude-matched direct
and random interventions. Compared with magnitude-matched direct
M4, gains were +7.32 pp on seed 3001, +20.33 pp on seed 3002, and
+15.09 pp on seed 3003. True and false propagations at sum nine
were 408/512 and 179/512 on seed 3001, and 441/512 and 77/512 on
seed 3002. Both off-state interactions strengthened relative to
native on all three seeds. Prefix-fed exact carry remained low
after replication. Across both feedback modes it was 1.30% on
seed 3001 versus 0.65% native, and 0.26% on seed 3002 versus
0.07% native. The sizable capability gains concern native-format
arithmetic in these tested weak checkpoints.
[Replication configurations and measurements](results/raw/replication) · [Independent recount](results/verification.json)

## Empirical conclusion

**YES, substantial functional improvement was demonstrated in
two of the three fixed weak recipients.** The five development
rounds tested 60 donor-guided configurations and ran entirely
on CPU. The strongest observed improvement came from adding
adapted receiver and relay directions at multiple output queries,
with the joint gate protecting no-carry examples. Finite omissions
and replay show a downstream causal effect beyond a uniform
overflow bias. The original sender and transit pathway is
outside the winning edit, carry-absent sum-nine errors remain,
and some short or mixed carry cohorts degrade. These results
establish a substantial improvement in the recipient's use of
existing arithmetic information under a controlled parameter
intervention. They leave whole-circuit transfer and robust
autoregressive capability unestablished.
