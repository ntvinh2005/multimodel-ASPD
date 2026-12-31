# Can the frozen M4 carry transplant change conditional computation?

**Outcome B — partial functional improvement.** The frozen injection
raises target overflow accuracy above a scalar-bias control, but its
logit response fails the paired two-off-state test for conditional
carry transfer. Transit and attention receiver injections support the
classification gain. Sender and MLP relay injections are dispensable
for that gain in these contexts. The seed-3003 result does not establish
general-purpose capability enhancement.

A follow-up fits seed-3003 recipient operators under the frozen dictionary and
compares their static writes with the original M4 injection on fresh paired inputs.
[Recipient adaptation report](../toy_recipient_adaptation_v1/REPORT.md)

## The ten-model study in context

| Stage | Result and scope |
|---|---|
| Original nat_v1 discovery | The ten models learned addition independently. The original single-feature attribution benchmark remained weak. Causal group tests established functionally corresponding local conditional-carry paths in M4 at digit 5 and M10 at digit 2 under the seed-2 dictionary. Complete global carry aggregation remained unresolved. |
| Native amplification | M6 was the one eligible model with measurable native headroom. Increasing its validated shared sender from α = 1 to 1.25 reduced carry accuracy from 99.10% to 95.39%, with 10 corrections and 466 corruptions. |
| Initial transplantation | Three weak trajectories and their later same-lineage donors were studied. None of the late donor scopes passed its causal eligibility checks, and none met the enhancement criterion. |
| Original-donor direct transplantation | All three weak checkpoints matched M4's architecture. Seed 3003 improved from 35.58% to 36.32% exact carry accuracy at raw λ = 0.10 with 142 corrections and 51 corruptions. Overflow in the carry-present, sum-nine cell rose from 10.55% to 27.34%, versus 14.84% for norm-matched random. The gain fell below the two-point general enhancement criterion and did not replicate in the other recipients. |

[Original completion results](../toy_completion_v1/SCIENTIFIC_REPORT.md) · [Cross-model discovery](../toy_cross_model_v1/REPORT.md) · [Amplification](../toy_amplify_v1/REPORT.md) · [Initial transplantation](../toy_transplant_v1/REPORT.md) · [Direct transplantation](../toy_direct_transplant_v1/REPORT.md)

## Final frozen test

The final run uses only weak seed 3003 and the 54 original M4 operator
occurrences at their archived matrices and token positions. The recipient
never receives oracle carry labels or activations computed by a donor
forward. The intervention adds the frozen writes evaluated on live
recipient projection inputs, at raw λ = 0.10. Matrix weights remain
identical. The matched random arm preserves the frozen control identities
and matches the full circuit's realized norm per example and slot.
The scalar bias is calibrated on fresh validation inputs to match the
average full-minus-native logit shift. It is then applied to overflow
digit 1 uniformly across inputs.

The 512 matched tuples use the original digit-5 holdout sampler and
change only the selected source and transit operand positions.
Each tuple contains all six arithmetic states. The two reported
interactions subtract the incoming-carry margin effect at sum eight or
ten from the incoming-carry effect at sum nine. The confidence intervals
resample complete tuples, balancing source-operand orientation.
The independent general holdout has 1,024 examples in each of seven
cohorts. General pooled carry comprises 6,144 inputs. The matched assay
holds out each ordered sequence, and the general holdout additionally
requires the reverse order to be held out. Recorded previous identities
and all three new input sets are disjoint.
[Protocol](PROTOCOL.md) · [Raw arrays and checksums](results/raw)

## Matched conditional computation

Each table cell contains 512 inputs. Counts are full-vocabulary overflow
argmax. The original direct study used independently sampled cells. Its
10.55% target baseline and this matched sample's 2.34% target baseline
describe different input distributions.

| Incoming carry | E5 sum | Expected overflow | Native | Full M4 | Matched random | Scalar bias |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0 | 512 | 512 | 512 | 512 |
| 1 | 8 | 0 | 512 | 512 | 512 | 512 |
| 0 | 9 | 0 | 511 | 500 | 509 | 510 |
| 1 | 9 | 1 | 12 | 53 | 27 | 32 |
| 0 | 10 | 1 | 512 | 512 | 512 | 512 |
| 1 | 10 | 1 | 512 | 512 | 512 | 512 |

The target cell improves from **2.34% to 10.35%**. The full
circuit gains **8.01 pp** relative to native (paired 95% CI 5.66 to 10.35),
**5.08 pp** relative to matched random (3.32 to 7.03), and **4.10 pp**
relative to scalar bias (2.34 to 6.05). It corrects 41 target overflow
predictions and corrupts none in that cell. Across all six cells, it
gains 30 correct overflow digits net, increasing overflow accuracy from
83.69% to 84.67%. In true-zero overflow states it increases incorrect
overflow-1 predictions from **1/1,536 to 12/1,536**. The bias arm
produces 2/1,536. The extra false positives all occur at sum nine with
incoming carry zero. Exact whole-answer accuracy on these matched
tuples declines by 0.88 pp (95% CI −1.24 to −0.52), from 49.09% to 48.21%.
[All matched states](results/matched_cells.csv)

The calibrated diagnostic adds +0.342927 to overflow digit 1. On
confirmation the full injection shifts the average margin by +0.3452
[0.3315, 0.3593]. It raises the mean overflow-1 margin in **all six**
cells. At sum nine the mean upward shift is +0.464 with incoming carry
zero and +0.485 with incoming carry one. The scalar accounts for
**20 of the 41 net target overflow corrections** made by the full arm.
The remainder shows an effect beyond this particular constant
comparator. It leaves open a context-dependent preference shift.

| Full minus comparator | Sum-nine vs. sum-eight interaction, logits [95% CI] | Sum-nine vs. sum-ten interaction, logits [95% CI] |
|---|---:|---:|
| Native | +0.0046 [−0.0009, +0.0105] | +0.0077 [+0.0029, +0.0125] |
| Norm-matched random | +0.0092 [+0.0040, +0.0149] | +0.0024 [−0.0028, +0.0076] |
| Scalar bias | +0.0046 [−0.0009, +0.0105] | +0.0077 [+0.0029, +0.0125] |

The full edit misses one off-state contrast against each comparator.
The observed difference in target correctness is stronger than the
evidence of a selective change in the causal effect of incoming carry.
The scalar's two interactions agree with native up to numerical
rounding, as a constant shift cancels in both contrasts.
[Interaction intervals](results/interactions.csv) · [Matched-state plots](results/causal_verification.pdf)

## Which injected groups matter?

Layers in the table and diagram are one-based. Physical token indices
are zero-based. The omission arms remove only the specified donor
writes. Putting any omitted group back reproduced full-injection logits
and receiver reads bit for bit.

| Arm | Target overflow correct / 512 | Whole-answer carry accuracy on general holdout | Target loss from omission, pp |
|---|---:|---:|---:|
| Full circuit | 53 | 35.79% | — |
| Without sender | 54 | 35.82% | −0.20 |
| Without transit | 31 | 35.58% | +4.30 [2.54, 6.25] |
| Without attention receiver | 26 | 35.09% | +5.27 [3.52, 7.23] |
| Without MLP relay | 54 | 35.79% | −0.20 |
| Sender only | 12 | 34.86% | — |
| Transit only | 29 | 35.14% | — |
| Sender plus transit | 29 | 35.11% | — |

Removing the sender lowers both small interaction terms relative to
full injection, yet it leaves target accuracy essentially unchanged.
Removing transit reduces the sum-ten comparison and has the opposite
effect in the sum-eight comparison. Removing the receiver lowers both
interactions and most of the classification gain. The MLP relay adds
no classification benefit at this dose. Sender plus transit recovers
exactly the same target count as transit alone. The nonadditive
sender–transit interaction is about 0.00003 and 0.00005 logits in the
sum-eight and sum-ten comparisons. These results distinguish the
groups that support the outcome from a jointly transplanted conditional
algorithm.

Finite measurements confirm that sender and transit omissions each
alter the native input to the injected receiver. At the target state,
the full-minus-omitted read coefficient for L2 O 702 is +0.00137 from
the sender and +0.01742 from transit. These are read coefficient
changes along a physical dependency. Native attention remains present
throughout, and the test does not isolate mediation of the upstream
effects through the donor receiver and MLP relay.
[Receiver coefficient effects](results/finite_receiver_reads.csv) · [Physical operator IDs](results/operators.csv)

```mermaid
flowchart LR
    S["Sender · 24 operators<br/>E1 token 10 · L1 O and down, L2 K/V"]
    T["Transit · 18 operators<br/>E5 token 6 · L1 O and down, L2 K/V"]
    R["Receiver · 6 operators<br/>L2 O at query token 12<br/>O702, O755, O139, O693, O370, O918"]
    L["Relay · 6 operators<br/>L2 MLP up/gate, query token 12"]
    Y["Overflow prediction<br/>Full 53/512"]
    S -->|"Finite receiver read shift<br/>Omit 54/512"| R
    T -->|"Finite receiver read shift<br/>Omit 31/512"| R
    R -->|"Receiver omission 26/512"| Y
    R -.->|"Archived route; recipient mediation unresolved"| L
    L -.->|"Relay omission 54/512"| Y
```

## General carry and scope of the result

All rows use the same 6,144 general carry inputs. Corrections and
corruptions are relative to the native checkpoint. The independent
no-carry cohort contains 1,024 inputs.

| Arm | Exact general carry | Change [95% CI] (pp) | Corrected / corrupted | False overflow 1 / 2,059 true-zero inputs |
|---|---:|---:|---:|---:|
| Native | 34.86% | — | — | 12 |
| Full M4 circuit | 35.79% | +0.93 [+0.59, +1.27] | 87 / 30 | 20 |
| Norm-matched random | 35.01% | +0.15 [−0.13, +0.41] | 41 / 32 | 15 |
| Scalar bias | 35.66% | +0.80 [+0.57, +1.04] | 52 / 3 | 17 |

The full edit beats random by 0.78 pp [0.42, 1.14], and its
0.13-point difference versus bias is compatible with zero
[−0.18, +0.46]. General carry overflow accuracy rises from 71.24%
to 75.28%, and propagated-digit accuracy from 27.93% to 30.15%.
The full edit corrupts one no-carry answer and corrects none there
(−0.10 pp [−0.29, 0.00]). These measurements support a localized
benefit beyond a simple bias in the targeted matched cell. The bias
explains much of the general exact-answer gain, and the two-off-state
interaction and omission results leave the computation-transfer claim
unresolved. There is one measured recipient and one frozen dose.
[General outcomes and omissions](results/general_accuracy.csv) · [Paired general comparisons](results/general_full_contrasts.csv)

Both matched random comparisons met the 1% norm requirement on all
33,792 matched and 78,848 general nonzero slot/example pairs. The
independent readback verified all raw array digests, exact counts,
matched contrasts and the absence of recorded input overlap. The file
and tensor fingerprints of the weak checkpoint remained unchanged.
The first calibration-only invocation stopped before evaluating any
held-out inputs because the archived sampler required extra sham
eligibility. The final invocation reused the stored calibration and
omitted that unused requirement. [Verification receipt](results/VERIFICATION.json) · [Reproduction](REPRODUCE.md)

## Tóm tắt tiếng Việt

Chúng tôi đưa các thành phần của mạch carry M4 vào một mô hình cộng yếu đã được huấn luyện độc lập.
Ở trạng thái cần truyền carry, số dự đoán overflow đúng tăng từ 12 lên 53 trên 512 ca ghép cặp, so với 32 ca của đối chứng chỉ tăng điểm cho chữ số 1.
Lợi ích về đáp án đầy đủ trên tập carry chung tăng 0,93 điểm phần trăm, còn đối chứng tăng điểm đạt 0,80 điểm.
Loại nhóm đọc điều kiện truyền hoặc nhóm nhận tín hiệu attention làm mất nhiều dự đoán đúng, trong khi loại nhóm gửi carry vẫn giữ được lợi ích chính.
Kết luận ở mức cải thiện chức năng một phần vì phép thử chưa chứng minh được mô hình yếu thực hiện lại phép truyền carry có điều kiện của M4.
