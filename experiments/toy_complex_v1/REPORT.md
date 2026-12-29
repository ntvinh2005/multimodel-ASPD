# Shared arithmetic circuits across four transit positions

The [component-localization follow-up](../toy_mechanism_v1/REPORT.md) traces the source carry, transit condition and combination roles within these seed-2 paths.

**M1, M2, M3, M4, M5 and M10 share a causally validated four-hop
carry pathway on dictionary seed 2.** The path
depends on each of the four intervening digit sums. In five of those models
(M2, M3, M4, M5 and M10), the four-hop path also has a validated downstream
MLP relay at the answer query. The initial holdout passed in five models.
M5 joined them after a targeted receiver extension on a separate holdout.
M9 remains a diagnostic because its decomposition fails individual
retention.


## What the four-hop circuit computes

For each transit pair, a sum of nine transmits the incoming carry, eight
kills it, and ten generates a carry independently. At digit 6 the full task
contains one generating digit and four transit digits. The experiment
changes one units operand to flip the initial carry, compares an equal-size
same-carry sham, and repeats the same coefficient edit after matching a
single blocker at each possible transit position. We hold the sender's
support and numerical edit fixed across the paired recipients. All six
input sequences in the tuple come from the original confirmation split.

The named sender is a coalition of operand-token rank-one operators.
Its capacity to transmit the counterfactual carry depends on the rest of the
arithmetic input. The receiver coalition acts at the answer query.
Clamping it during the sender edit prevents a fraction of the transfer.
Replaying its measured coefficients on a clean recipient recovers a
carry-specific effect. Random, low-association learned and norm-matched
edits are evaluated at the same physical locations. The original numerical
thresholds apply, with an additional positive specificity test at each
blocker position for the longer chains.

There are 96 matched tuples per off condition, 48 in each carry direction.
Intervals use 4,000 stratified tuple-bootstrap draws. The per-position
contrasts additionally report their actual counts. Contexts and models are
fixed. These are sample intervals for the recorded tests.

## Four-hop results and component dependencies

The table shows the kill control from the initial holdout in signed answer
logits. Both kill and generate controls passed in every model in the table.
The entire initial study contains 960 distinct confirmation tuples,
evaluated in each source model. The same cases across models support
paired comparison.

| Model | Receiver | Sender transfer | Off-state transfer | Blocked at receiver | Receiver replay |
|---|---|---:|---:|---:|---:|
| M1 | Layer 2 attention output | 34.06 [33.06, 34.96] | 1.02 [0.52, 1.62] | 15.54 [15.07, 15.94] | 22.45 [21.57, 23.31] |
| M2 | Layer 2 attention output | 35.77 [35.43, 36.08] | 0.14 [0.08, 0.20] | 13.78 [13.24, 14.28] | 17.94 [17.04, 18.90] |
| M3 | Layer 2 attention output | 31.60 [30.49, 32.70] | 0.06 [0.03, 0.09] | 15.59 [14.82, 16.37] | 24.18 [23.32, 25.10] |
| M4 | Layer 2 attention output | 35.58 [34.82, 36.25] | 0.95 [0.34, 1.74] | 32.33 [31.64, 32.98] | 33.73 [32.69, 34.71] |
| M10 | Layer 3 attention output | 32.27 [31.06, 33.49] | 0.22 [0.10, 0.39] | 25.15 [24.49, 25.77] | 24.40 [22.94, 25.99] |

The sender spans distinct operators across models. M1 includes keys, values
and earlier MLP writes. M2 includes MLP reads and writes and value
projections. M3 uses a mixture of first-layer attention and MLP operators
and second-layer values. M4's group includes an earlier attention output
and MLP writes in addition to keys and values. M10 uses a layer-2 MLP write
and layer-3 keys and values. These descriptions enumerate physical probe
locations. The arithmetic equivalence comes from the matched causal
transfer, blocking and replay.

Equation 27 ranks directed links by the contextual derivative times the
actual component coefficient. Under the shared-support finite probe,
M1's leading layer-2 value to attention-output link changes the downstream
coefficient by 0.29 on average in the propagating arm paired with off sum
ten. M3's leading first-layer MLP-write to second-layer attention-output
link changes it by −0.07 in the propagating arm paired with off sum eight.
Some individual effects vanish when the gate intersection removes support.
In the off-sum-eight comparison the two leading finite probes are zero in
M1, M2 and M4. The coalition interventions establish causal transfer in
both control comparisons independently of those singleton effects. The
component receipts specify source and destination tokens and separate
finite read coefficients from answer-logit mediation.

The units operand is later in the causal input sequence than more
significant operand tokens. Its edit cannot travel backwards through
those earlier positions. The blockers establish dependence on every
transit sum, and the probes identify parameter dependencies at the sender
and answer query. The experiments leave open how each model combines the
four transit tests internally. A positional ripple path is not required
for this computation.

## Downstream MLP relay and fresh coverage extension

The 192 fresh tuples preserve both off conditions and the four transit
positions. We replay the attention-output receiver's endogenous
counterfactual response, then clamp the selected later MLP reads while
replaying it. A separate MLP replay uses the responses elicited by that
attention edit. This tests an ordered dependency at the answer query and
compares it with MLP replay in norm-matched random directions.

M2, M3 and M4 pass the relay criterion through layer-2 MLP up and gate
components. M10 passes through layer-3 MLP components. M5 passes through
layer-1 MLP components and gains four-hop coverage. The six added M5
components increase the amount blocked to 2.45 [1.98, 2.90] and
2.48 [1.97, 2.99] logits for the two conditions. They clear the original
20% threshold, with the same sender and both blocker truth-table tests.
The isolated M5 relay transfers a smaller share of the effect. Its
MLP-only replay beats the matched control under both off-state comparisons.

| Model | Later MLP layer | Relay block specificity, off sum eight | Relay replay specificity, off sum eight |
|---|---:|---:|---:|
| M2 | 2 | 9.19 [8.90, 9.49] | 4.50 [4.36, 4.65] |
| M3 | 2 | 26.39 [25.42, 27.39] | 19.83 [19.28, 20.39] |
| M4 | 2 | 19.51 [19.18, 19.82] | 15.75 [14.96, 16.56] |
| M5 | 1 | 0.22 [0.16, 0.28] | 0.17 [0.11, 0.23] |
| M10 | 3 | 12.44 [11.61, 13.26] | 6.21 [5.63, 6.79] |

All 20 leading relay probes across the five validated models and two
control comparisons agree in sign between the mean contextual Equation 27
estimate and mean finite ablation in the matched propagating arms. For
example, M3's leading relay probe changes a downstream read by 4.56
coefficient units versus a first-order estimate of 3.79. The finite
coefficients verify directed operator dependencies. The paired relay
experiments establish their tested group-level arithmetic role.

The extended M1 pathway still passes the four-hop tests. Its proposed
MLP relay produces a carry-specific replay, but the norm-matched replay
control is stronger. The distinct M6 sender proposal improves mean
generate-state leakage, but its interval fails the leakage bound in both
fresh conditions. M6's strongest complete result remains three hops.

## Models with partial or alternative behavior

M5 passes local carry generation, two-hop and three-hop tests on the initial
holdout. Its one-hop and four-hop sender transfers are selective. The
selected receivers intercept too little of those two effects. At four hops,
the original receiver blocks about 0.45–0.56 logits of a 10.05–11.16 logit
transfer. M6 passes initial one- through three-hop tests and the four-hop
kill control. For the initial four-hop generate control its off-state
transfer is 1.25 logits of a 5.43-logit propagating response. The interval
fails the prespecified leakage bound. The fresh follow-up above establishes four-hop coverage for M5 and leaves
M6 at partial coverage.

M7 and M8 both retain native local carry behavior. Their native accuracy
on the local-generation tuples is 99.7% and 100.0%. On one-hop pass-arm
inputs where full propagation and a one-step rule predict different answers,
M7's predictions match one-step behavior in 83.0% of 288 informative
sequences and M8's in 97.9%. At four hops the respective shares are 65.3%
and 68.4%, also among 288 informative sequences. The remaining effects
are compatible with partial propagation or other heuristics. Their tested
groups do not establish the conditional transmission mechanism. These
behavioral comparisons cannot distinguish rules that predict the same
answer within a context.

M9's seed-2 decomposition retains 88.24% of native accuracy. Its native
intervention diagnostics pass both propagation controls at each tested
depth. They remain ineligible for an individual faithful-decomposition
claim. No source model or dictionary is trained or repaired here.

## Integrated arithmetic

We tested whether independent parameter edits at the carry source and
local operand produce the exact digit `(D5 + E5 + carry) mod 10`. Each of
the seven models that passed both two-hop ladder tests received the four
factorial interventions in two separate strata of 96 tuples. The clean
recipient, carry-only, local-operand-only and joint cells have distinct
correct digits. Matched controls preserve the local sum or carry state.

No model meets the full integration criterion. M10 is the closest on
nonwrapping tuples. Its carry-only intervention yields the exact digit in
96/96 cases, its local edit in 90/96, and the joint edit in 87/96.
On the wrap stratum it achieves 96/96, 52/96 and 51/96 respectively.
The native unedited factorial inputs are correct in all these cases.
The M10 local operand edit shifts the expected preference by 30.40 logits
without wrap, but the carry receiver blocks about zero of that local-only
shift. Other models also lose most joint-output accuracy when the local
operand branch changes. These outcomes support distinct local and carry
effects and leave their complete parameter-level composition unresolved.

## Complexity versus coverage

Validated means both held-out conditions pass the complete rule. Partial
means one condition passes or the intervention produces some selective
causal evidence while a required control or effect bound fails. Candidate
means discovery yielded a positive proposal pending strong confirmation.
Insufficient means the tested evidence did not support a pathway or there
was no eligible integrated test. Ineligible denotes the prior individual
retention failure even when the diagnostic native pathway responds.

| Model | One-step | Conditional | Two hops | Three hops | Four hops | Integrated |
|---|---|---|---|---|---|---|
| M1 | Partial | Validated | Validated | Validated | Validated | Partial |
| M2 | Partial | Validated | Validated | Validated | Validated | Partial |
| M3 | Insufficient | Validated | Validated | Validated | Validated | Partial |
| M4 | Partial | Validated | Validated | Validated | Validated | Partial |
| M5 | Validated | Partial | Validated | Validated | Validated | Partial |
| M6 | Partial | Validated | Validated | Validated | Partial | Partial |
| M7 | Partial | Partial | Insufficient | Insufficient | Insufficient | Insufficient |
| M8 | Partial | Insufficient | Insufficient | Insufficient | Insufficient | Insufficient |
| M9 | Ineligible | Ineligible | Ineligible | Ineligible | Ineligible | Ineligible |
| M10 | Partial | Validated | Validated | Validated | Validated | Partial |

| Computation | Validated models | Count among nine eligible |
|---|---|---:|
| One-step generation | M5 | 1 |
| Conditional transmission | M1, M2, M3, M4, M6, M10 | 6 |
| Two-hop propagation | M1, M2, M3, M4, M5, M6, M10 | 7 |
| Three-hop propagation | M1, M2, M3, M4, M5, M6, M10 | 7 |
| Four-hop propagation | M1, M2, M3, M4, M5, M10 | 6 |
| Four-hop propagation with downstream MLP relay | M2, M3, M4, M5, M10 | 5 |
| Integrated arithmetic | — | 0 |

## Evidence limits

The tests localize conditional carry influence and identify a causally
participating receiver. They do not decompose every internal suboperation.
Shared encoder support is fixed per recipient. Native operators outside the
intervention remain active. The longer-chain protocol varies matched edit
size and blocker position to preserve support in the original split.
Three-hop tests end at an ordinary sum digit and four-hop tests end at the
overflow digit. Differences between those contexts therefore reflect
readout position as well as chain depth.

Local-generation, propagation and integrated tests require different
matched counterfactuals. Their coverage need not be monotone. A model
can pass long carry generation and propagation while the specific local
receiver proposed by the independent Level-1 test remains unresolved.
The results neither rerun nor revise earlier Q1 or cohort-wide seed results.

## Artifacts

- [Protocols](PROTOCOL.md), [downstream relay](RELAY.md), and
  [integrated arithmetic](INTEGRATION.md).
- [Circuit diagrams](results/circuits.pdf), [coverage matrix](results/coverage.csv),
  and [intervention contrasts](results/effects.csv).
- [Held-out tuples, raw intervention results, and native rule comparisons](results).
- [Exact checkpoint and reproduction commands](REPRODUCE.md).
