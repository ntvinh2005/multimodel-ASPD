# Donor-guided transplantation of the M4 conditional-carry circuit

**Partial functional improvement.** At the same write budget, the
donor-guided static edit improved exact carry accuracy from 35.14%
to 38.07% and outperformed direct M4 at 35.92%. It improved both
predeclared conditional interaction contrasts and passed all capability
criteria on seed 3003. The receiver-to-relay replay supported a
downstream causal dependency. The two expected upstream dependencies
failed the transfer tests. Raw adapted writes substantially damaged
general arithmetic accuracy.

The [multi-position follow-up](../toy_transplant_ceiling_v1/REPORT.md) tests the previous ceiling and replicates a fixed downstream adaptation across the three weak recipients.

## Experimental setup

This experiment fits an interface to the original M4 computation for
one independently trained weak model, seed 3003. It uses seed 2 and
all 54 archived occurrences in the M4 digit-5 circuit. The sender has
24 occurrences, transit has 18, and the attention receiver and MLP
relay have six each. The donor and recipient transformers, the old
ASPD dictionary and both original parameter banks stay frozen. The
previous donor validation, direct injection, and weak-model
reconstruction experiments are the references.
[Cross-model donor evidence](../toy_cross_model_v1/REPORT.md) · [Direct injection](../toy_direct_transplant_v1/REPORT.md) · [Causal verification](../toy_transplant_verification_v1/REPORT.md) · [Recipient reconstruction](../toy_recipient_adaptation_v1/REPORT.md)

The fit uses 2,304 paired sequences, including 1,152 previously recorded
inputs, and holds out 768 calibration pairs. Each term's ridge target
is the original donor coefficient on a paired input. Each orthogonal
write map is fit on paired centered native projection outputs, with
one rotation per matrix. The map's linear part rotates the original
donor write vector. The logistic gate learns the original ensemble's
binary support from the weak model's same-site projection input.
Donor and ensemble forwards occur in the offline capture. Arithmetic
targets and final answer logits are outside the fit. At inference,
the selected rank-one terms read the weak model's own live activation
at the archived layer, projection and token. The zero-strength check
reproduced native logits exactly.
[Protocol](PROTOCOL.md) · [Physical components](results/operators.csv) · [Reproduction](REPRODUCE.md)

## Can the weak model supply the required interface?

Median read correlation on the 768 held-out calibration pairs was
0.775 for the 54 selected components and 0.771 for the 54 random
components. Read FVU fell from 1.679 to 0.400 for the selected
components. Random components also benefited from fitting, from
13.806 to 0.406. Medians operate across component occurrences.
Errors in the active contexts matter for a gated edit. The receiver's
median read FVU was 0.178 across all pairs and 2.325 when restricted
to instances where the donor component was active. Some needed receiver
coefficients therefore remained poorly recovered in the contexts where
their writes were enabled.

| Selected group | Occurrences | Median read FVU | Median FVU on gate-active examples | Read correlation | Gate precision | Gate recall | Gate agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sender | 24 | 0.420 | 0.427 | 0.764 | 98.65% | 98.95% | 97.74% |
| Transit condition | 18 | 0.413 | 0.413 | 0.767 | 98.99% | 99.49% | 98.53% |
| Attention receiver | 6 | 0.178 | 2.325 | 0.907 | 94.85% | 94.93% | 94.92% |
| MLP relay | 6 | 0.201 | 0.202 | 0.894 | 98.80% | 99.06% | 98.22% |
| Selected total | 54 | 0.400 | 0.421 | 0.775 | 98.55% | 98.91% | 97.75% |
| Random total | 54 | 0.406 | 1.952 | 0.771 | 94.01% | 87.43% | 99.32% |

Precision, recall and agreement pool the component-input observations.
Gate positives occupied 36,725/41,472 selected observations and
1,543/41,472 random observations. A per-component majority prediction
would agree 88.80% and 98.19% of the time respectively. The high
random-gate agreement reflects its sparse support. The learned random
receiver gate called zero positives on the calibration holdout.

Across physical matrix-token sites the median held-out write FVU
was 13.164 after orthogonal alignment and 14.022 with centered
identity. This improvement still leaves a residual far larger than
within-coordinate recipient activation variance. These data support
predictability for many reads and gate states, together with a weak
native-output alignment. An orthogonal map preserves donor-vector
norm and cannot by itself reconcile magnitude differences.
[Per-context read and gate metrics](results/read_gate_metrics.csv) · [Write alignment](results/write_alignment.csv)

## Held-out capability

Both discovery regimes froze λ = 0.10. The matched regime chose
static support. The raw regime retained learned gates under the
predeclared fallback because every positive adapted raw setting
failed the discovery no-carry limit. The two regimes share the same
7,168 general confirmation inputs. There are 1,024 examples in each
of the seven cohorts, including 6,144 examples across the six carry
cohorts. The historical direct M4 arm uses the same dose as the
common-dose direct M4 arm, so those two rows have identical results.

| Arm | Matched exact carry | Change vs native [95% CI], pp | Matched corrected / corrupted | Matched exact no-carry | Raw exact carry |
|---|---:|---:|---:|---:|---:|
| Native | 35.14% | — | — | 99.02% | 35.14% |
| Direct M4 | 35.92% | +0.78 [+0.47, +1.11] | 76 / 28 | 98.93% | 35.92% |
| Donor-guided static | **38.07%** | **+2.93 [+2.38, +3.47]** | **234 / 54** | 98.73% | 8.54% |
| Donor-guided learned gate | 37.79% | +2.65 [+2.15, +3.17] | 218 / 55 | 98.83% | 9.21% |
| Previous recipient ASPD | 35.30% | +0.16 [−0.20, +0.52] | 69 / 59 | 98.83% | 35.27% |
| Adapted random static | 34.96% | −0.18 [−0.47, +0.11] | 34 / 45 | 99.02% | 34.34% |
| Adapted random learned gate | 35.09% | −0.05 [−0.29, +0.18] | 25 / 28 | 99.02% | 34.62% |
| Scalar overflow bias | 36.74% | +1.60 [+1.27, +1.90] | 102 / 4 | 99.02% | 33.87% |

The selected matched edit corrected 234 carry answers and corrupted
54. Its relative error reduction was 4.52% [3.69%, 5.31%]. It beat
direct M4 by **2.15 pp [1.63, 2.65]**, adapted static random by
**3.11 pp [2.57, 3.61]**, and the scalar by **1.33 pp [0.90, 1.79]**.
It also improved exact carry over the previous recipient ASPD bank by
2.77 pp [2.25, 3.34]. Exact no-carry declined by three of 1,024
answers, or −0.29 pp [−0.68, 0.00]. The strongest exact-answer gain
was +9.77 pp [7.81, 11.53] in the two-hop cohort. Mixed carry cases
had zero net exact improvement. Pooled carry overflow and propagated
destination digits improved by +17.01 and +10.50 pp respectively.

All 78,848 static carry and no-carry input-slot writes matched direct
M4 within 1%, and the adapted static random arm matched all of them too.
Learned gates leave zero writes at inactive sites. The selected group's
learned-gate counterpart used 99.76% of the direct total write norm.
The random learned-gate arm used only 11.79%, so the shared versus random
comparison is best controlled by the two static arms.

The budget-matched policy takes a direct-M4 edit on a separate weak-model
pass to set the per-input write magnitudes. These magnitudes come from
the fixed donor operators applied to the weak model's activations.
The strong model and the ensemble provide no inference-time inputs.
This comparison establishes a benefit for the adapted directions under
the tested budget. Raw adapted learned-gate writes were 5.81 times
larger than direct M4 in total and cut no-carry exact accuracy to
34.57%, with 167 carry corrections and 1,760 corruptions. Raw static
writes were 6.05 times larger and dropped carry accuracy to 8.54%.
[Paired accuracy, propagated-digit scores and corrections](results/general_accuracy.csv) · [Strength curves](results/curves.pdf)

## Are the improvements specific to conditional carry?

All six states have 512 held-out cases. The other three transit sums
are held at nine. Off-state contrasts compare how changing incoming
carry changes the margin between overflow logits 1 and 0 at sum nine
versus the same incoming-carry change at sum eight or ten.

| Incoming carry | Transit sum | Correct overflow | Native | Direct M4 | Matched static | Matched learned gate | Static random | Scalar bias |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0 | 512 | 512 | 512 | 512 | 512 | 512 |
| 0 | 9 | 0 | 512 | 503 | 374 | 394 | 512 | 499 |
| 0 | 10 | 1 | 512 | 512 | 512 | 512 | 512 | 512 |
| 1 | 8 | 0 | 512 | 512 | 512 | 512 | 512 | 512 |
| 1 | 9 | 1 | 18 | 62 | **298** | 289 | 11 | 71 |
| 1 | 10 | 1 | 512 | 512 | 512 | 512 | 512 | 512 |

Target overflow accuracy improved from 3.52% native and 12.11% under
direct M4 to **58.20%** for matched static adaptation. Its paired
advantage over direct M4 was +46.09 pp [41.80, 50.39]. Compared with
the scalar control, which adds +0.6574 to the overflow-1 logit, the
adapted edit gained +44.34 pp [40.04, 48.63]. The two margin
interactions also improved relative to the scalar. Thus the matched
edit does more than raise every overflow-1 logit by the same amount.
It still falsely predicts overflow 1 on 138/512 carry-absent
sum-nine inputs, versus 9/512 under direct M4 and 13/512 for the scalar.
Off-state digit predictions at sums eight and ten stayed exact. The
matched learned gate had 20 fewer false positives than matched static,
nine fewer correct target outputs, and stronger interaction estimates.
Its whole-answer gain at this dose was slightly smaller.

| Matched static minus comparator | Sum 9 vs. 8 interaction [95% CI], logits | Sum 9 vs. 10 interaction [95% CI], logits |
|---|---:|---:|
| Native | +0.750 [+0.673, +0.829] | +0.784 [+0.707, +0.863] |
| Direct M4 | +0.742 [+0.666, +0.820] | +0.772 [+0.696, +0.850] |
| Adapted static random | +0.766 [+0.688, +0.846] | +0.797 [+0.717, +0.877] |
| Scalar bias | +0.750 [+0.673, +0.829] | +0.784 [+0.707, +0.863] |

The raw learned-gate edit had 500/512 correct target overflows and
912/1,536 false overflows across true-zero states. Its sum-eight
interaction contrast versus native was negative. Its apparent target
gain is accompanied by a large general overflow preference and answer
damage. This reinforces the importance of the matched-budget result.
[All matched states](results/matched_states.csv) · [Whole-tuple interaction intervals](results/matched_contrasts.csv)

## Which injected groups carry the benefit?

The positive target effects triggered the predeclared bounded omission
tests in both regimes. The table reports the selected matched arm.
Removing a group suppresses only its injected writes. The original
recipient projection remains in place. Reinstating all four groups
reproduced the selected arm's overflow logits bit for bit.

| Omitted group | Exact carry after omission | Correct target overflow / 512 | Full minus omission target accuracy [95% CI], pp |
|---|---:|---:|---:|
| None | 38.07% | 298 | — |
| Sender | 37.61% | 296 | +0.39 [0.00, 0.98] |
| Transit condition | 37.94% | 309 | −2.15 [−5.47, +1.17] |
| Attention receiver | 36.25% | 23 | +53.71 [+49.41, +58.01] |
| MLP relay | 38.02% | 269 | +5.66 [+3.71, +7.62] |

The receiver contributes 112 net carry answers and most of the
target classification gain. Removing the sender or transit group
increased both conditional interaction estimates. To test mediation,
the analysis first removed a parent group, measured the change in
the child's actual injected write, and replayed the full-treatment
child write in the parent-omitted weak forward. The random parent
comparison uses the same positions and matches realized magnitudes
when the random operator is active.

| Tested dependency | Target child write change above random [95% CI] | Replay interaction vs. sum 8 | Replay interaction vs. sum 10 |
|---|---:|---:|---:|
| Sender → receiver | +0.00035 [+0.00023, +0.00047] | −0.0640 [−0.0796, −0.0491] | −0.0619 [−0.0775, −0.0470] |
| Transit → receiver | −0.00259 [−0.00354, −0.00167] | −0.0980 [−0.1406, −0.0578] | −0.0909 [−0.1329, −0.0503] |
| Receiver → relay | +0.09092 [+0.08622, +0.09566] | +0.0187 [+0.0147, +0.0230] | +0.0198 [+0.0156, +0.0240] |

Receiver-to-relay replay restored a small positive portion of both
conditional contrasts. The two proposed upstream routes failed the
required replay signs, and transit's child-write change was below the
matched random comparison. The pattern is consistent with an adapted
receiver and relay improving the weak model's use of information
available in its existing forward pass. It leaves transfer of the
original connected conditional computation unresolved.
[Group omissions](results/group_omissions.csv) · [Replay tests](results/finite_replay.csv) · [Raw confirmation data](results/raw)

## Scientific assessment

The matched static edit met the four capability requirements on
the one tested weak recipient. The evidence supports a partial
functional improvement through donor-guided operators, with better
whole-answer performance than direct M4, the previous recipient
fit, and the matched random adaptation. The largest target effects
depend on the downstream receiver. The carry-absent sum-nine errors,
poor native-output alignment, and failed upstream dependencies
limit the stronger mechanism claim. The CPU-only run used no new
decomposition or transformer fitting and was confined to seed 3003.
[Independent verification](results/verification.json)

## Tóm tắt tiếng Việt

Khi khớp độ lớn tín hiệu chèn, adaptation theo M4 nâng độ chính xác
trên bài cộng có nhớ từ 35,14% lên 38,07%, cao hơn mức 35,92% khi chèn
trực tiếp M4. Trên 6.144 bài có nhớ, phương pháp sửa đúng 234 đáp án
và làm sai 54 đáp án vốn đúng, đồng thời làm mất ba đáp án đúng trên
1.024 bài không nhớ. Trong trường hợp cần truyền carry qua tổng 9,
overflow đúng tăng từ 62/512 với M4 trực tiếp lên 298/512, nhưng model
cũng báo dư carry ở 138 trường hợp tổng 9 mà carry đầu vào bằng 0.
Thử nghiệm bỏ nhóm và phát lại tín hiệu cho thấy nhóm nhận ở attention
đóng vai trò chính và có liên kết xuống MLP. Hai đường đi từ nhóm tạo
carry và nhóm điều kiện truyền chưa đạt kiểm tra nhân quả, vì vậy kết quả
xác nhận cải thiện chức năng trên seed 3003 và chưa xác nhận chuyển
thành công toàn bộ mạch tính toán gốc.
