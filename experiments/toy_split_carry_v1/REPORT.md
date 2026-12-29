# Separate carry routing and generation in M4

[The four-transit follow-up confirms E3 generation and tests global aggregation across the full logical state space.](../toy_m4_circuit_v1/REPORT.md)

M4's layer-2 transit keys causally control the effect of incoming carry
at all four transit positions. Separate non-key groups generate the
overflow from zero incoming carry at digits 2, 4 and 5. The corresponding
digit-3 group falls short of the exact-digit criterion on both the primary
holdout and the ordered-read follow-up. Joint tests show that transferring
the higher digit's non-key kill-state contribution restores the correct
priority over a lower generated carry in both tested orderings. The
physical operator that integrates all four transit positions is unresolved.

## Local roles and component identities

We froze one key group per position from the earlier
[component localization study](../toy_mechanism_v1/REPORT.md). The
generate search compared at most three partitions of the same archived
transit proposals. It added no operators outside those proposals.
Each test uses the original model-specific rank-one write under its
clean recipient gate. Contextual Equation 27 nominates edges and
finite matrix-output subtraction verifies their effect in the
recorded recipient states.

The 64 fresh local tuples per digit retain the two incoming carry
states, transit sums eight, nine and ten, and matched sham donors.
The initial rejection sampler found 42 of the required 64 at digit
3 with the historical exclusions in force. Confirmation restarted
before any scientific output was measured. The [recovery join](SAMPLER_RECOVERY.md)
kept the sealed operator choices and thresholds. It allows compensated
changes of both transit operands where needed to match an eligible
off pair. Every core factorial and control input remains in the
original split. The archived inputs distinguish D-only, E-only and
compensated edits. A separate same-sum generate sham and available
sum-eleven or sum-twelve donors test generalization beyond sum ten.

The layer-2 key groups act at the E operand of the edited transit.
They suppress the conditional carry contrast in both off comparisons
and pass the reverse, identity, gate-only, matched direction, receiver
blocking and replay controls. The generate edit uses separate
operators with zero incoming carry. Its increment measures the
non-key group's effect beyond the same key edit. The table reports
the first holdout, with 95% paired bootstrap intervals in logits
and exact argmax across the ten valid output digits.

| Transit digit | Layer-2 key IDs | Non-key operators | Generate increment over key alone | Exact generated digit | Baseline receiver block |
|---|---|---:|---:|---:|---:|
| 2 | 942, 680, 141, 731 | 13 | 38.16 [38.10, 38.21] | 64/64 | 36.64 [36.52, 36.75] |
| 3 | 942, 141, 731, 680 | 11 | 31.57 [30.19, 32.82] | 60/64 | 30.72 [29.35, 31.97] |
| 4 | 680, 942, 141 | 14 | 38.05 [37.97, 38.14] | 64/64 | 0.43 [−0.50, 1.77] |
| 5 | 942, 680, 731, 348, 141 | 13 | 38.95 [38.82, 39.08] | 64/64 | −3.21 [−3.38, −3.03] |

A key-only edit toward the generate state shifts the zero-carry
preference by about −1 logit at every digit. The full non-key edit
produces the generated digit in almost every case. Native
generate-group ablation removes 22.81–29.05 logits of the
generated preference. The generation role passes at digits 2, 4
and 5 on the first holdout. Digit 3 misses the 95% exact-digit
requirement despite a positive paired effect. An earlier D-operand
dependency through layer-1 key 182 is supported by ablation and
transit-key restoration at digits 2 and 3 on these tuples. The
restoration fraction falls below criterion at digits 4 and 5 in
this experiment. The prior digit-5 rescue remains valid in its
original context.

The units group feeds the layer-2 overflow attention receiver at
query token 12. The candidate propagation keys occupy E2 through E5
tokens 9 through 6. The non-key groups include same-layer values
and earlier physical writes at the corresponding operand. The
receiver group includes components 702, 139 and 693. At digits 4
and 5 the original receiver clamp intercepts little of the
independent generation effect, so its known propagation role does
not complete the generate readout. Exact coordinates and inputs,
clean-coefficient and induced-output statistics are archived for
both roles. The component-level evidence leaves the internal
comparison primitive open wherever an individual detector has
not been identified.

## Generation readout at the overflow query

The fresh readout test adds six Equation 27–ranked L2 output operators
at query token 12 to the archived receiver and MLP relay. Digit 4 adds
117, 119, 510, 525, 345 and 603. Digit 5 adds 117, 119, 510, 525, 345
and 421. Both extensions preserve 48/48 exact generated digits and
pass the full role and readout tests. Blocking the extended query group
removes 15.19 [14.83, 15.56] logits at digit 4 and 12.96 [12.79, 13.13]
at digit 5. Restoring it after ablating the native generator recovers
28.51 [27.87, 29.15] and 27.98 [26.91, 28.97] logits.
At the native sum-ten state with zero incoming carry, subtracting
L2 output component 510 reduces the read coefficient of L2 MLP-up
component 475 by 0.081 at digit 4 and 0.079 at digit 5 on average.
Component 117 also has a finite dependency into that MLP component.
These tests validate the query extension as a group. They leave each
member's individual arithmetic role open.

At digit 3, ordered donor coefficient clamps on the same operators
pass the paired intervention and readout checks. Exact overflow remains
43/48. Recomputing physical inputs between clamps leaves an upstream
generation discrepancy. The final bounded extension adds L1 MLP-down
components 110, 955, 1016 and 597 at E3 (token 8). They already appear
in at least two validated neighboring generator groups. On the 32
sealed discovery tuples the extension raises the mean increment from
32.07 to 37.54 logits and leaves exact accuracy at 32/32. The frozen
selection rule requires an accuracy improvement, so the extension
remains a proposal and no additional holdout was opened.

## Simultaneous transit edits and precedence

Seven matched joint motifs use 48 fresh tuples each, balanced over
the two source carry states. A tuple contains the pass recipient,
a source-flip donor, each independent transit donor, and true joint
inputs for both carry states. At the model the source and two
transit edits can be applied independently. The test compares
all eight edited cells with their exact arithmetic outputs and
measures receiver and MLP blocking and replay against matched controls.

| Lower transit | Higher transit | Original joint edit | Both off-state answers |
|---|---|---|---|
| Digit 2 sum 8 | Digit 3 sum 8 | Passed | Exact in every tested joint cell |
| Digit 4 sum 8 | Digit 5 sum 8 | Passed | Exact in every tested joint cell |
| Digit 2 sum 8 | Digit 4 sum 10 | Passed | Exact in every tested joint cell |
| Digit 2 sum 10 | Digit 4 sum 8 | Failed | Digit 1 in all 48 joint cases, expected 0 |
| Digit 3 sum 8 | Digit 5 sum 10 | Passed | Exact in every tested joint cell |
| Digit 3 sum 10 | Digit 5 sum 8 | Failed | Digit 1 in all 48 joint cases, expected 0 |
| Digit 2 sum 10 | Digit 5 sum 10 | Passed | Exact in every tested joint cell |

The two failed motifs also output one in all 48 joint-plus-source
edits. Each passes the paired receiver and relay interaction
criteria. They leave the wrong absolute bit after the paired
incoming-carry difference is suppressed. This is why suppression
and mediation alone cannot establish the complete arithmetic
function. The physical causal context permits parallel attention
aggregation. The later units token cannot send information
backward to earlier transit operand tokens.

### Resolving the higher kill

The two failed orderings were revisited with 48 fresh matched tuples
each. Ordered clamping with independent donors and ordered clamping
with a true joint donor leave many incorrect overflow digits.
A fourth edit also clamps the higher digit's already selected
non-key group using its matched sum-eight donor. Both mixed orderings
then produce the correct overflow in 48/48 joint cases and 48/48
joint-plus-source cases. Each of those cells has 24 cases for each
incoming carry direction. The original thresholds still apply to
every edited cell.

| Lower generate and higher kill | Joint exact, keys only in the higher kill | Joint exact, ordered with higher kill content | Full factorial result |
|---|---:|---:|---|
| Digit 2 and digit 4 | 0/48 additive, 1/48 ordered | 48/48 | Passed |
| Digit 3 and digit 5 | 0/48 additive, 30/48 ordered | 48/48 | Incomplete. Isolated digit-3 generate is exact in 21/24 and 22/24 for the two source strata. |

Six of seven motifs have a passing protocol across the original and
targeted held-out tests. The results support a higher-place kill
contribution beyond key routing. They establish precedence for these
two tested position pairs and leave the mechanism of four-position
aggregation unresolved. Both successful mixed-order joint cells come
from the same follow-up tuples as their variant comparisons.

## Cross-model comparison and scope

This study measures the split roles in M4. The archived roles and
the four-hop source-to-receiver results remain separate evidence in
the other models. In particular, support for native attention
combination in M2 and M3 does not establish their independent
generate pathways. Shared dictionary IDs identify comparison
points whose role still requires the same intervention test.

| Model | Source carry detection | Split propagate | Split generate | Combination | Global aggregation | Prior receiver/MLP | Complete circuit |
|---|---|---|---|---|---|---|---|
| M1 | Digits 2–5 | Untested | Untested | Receiver at digit 3 | Unresolved | Four-hop receiver | Unresolved |
| M2 | Digits 3–5 | Untested | Untested | Same-layer attention at 3–5 | Unresolved | Four-hop receiver and relay | Unresolved |
| M3 | Digits 2–5 | Untested | Untested | Initial same-layer evidence at 2, 4 | Unresolved | Four-hop receiver and relay | Unresolved |
| M4 | Digits 3–5 | Digits 2–5 | Digits 2, 4, 5 | Same-layer attention | Six of seven motifs pass across holdouts. Aggregation site unresolved | Four-hop carry receiver and relay | Unresolved |
| M5 | Local one-step result | Untested | Untested | Unresolved | Unresolved | Four-hop receiver and relay | Unresolved |
| M10 | Digits 2–5 | Untested | Untested | Controlled receiver at digit 2 | Unresolved | Four-hop receiver and relay | Unresolved |

All measurements use the archived seed-2 checkpoint on CPU.
The missing M4 dependencies include digit-2 source carry detection,
digit-3 generation, operand mediation at digit 4 and the physical site
of four-position aggregation. We kept the new split tests to M4 so the
cross-model comparison rests on the measured reference roles.

## Component-level interpretation

| Group | Physical input | Computation supported by intervention | Downstream output |
|---|---|---|---|
| D-operand routing | Earlier D operand at token 5 − k | L1 key 182 is upstream of the E-transit key contribution in the tested digit-2 and digit-3 contexts | A restored edit at the later E operand reconstitutes the conditional effect |
| Units carry | Operand information at E1, token 10 | The archived model-specific reads transfer the source carry contrast at digits 3–5 | Attention source keys and values carry source-dependent information to the overflow query |
| Propagate | L2 key reads at E2–E5, tokens 9–6 | Under matched off edits the group changes the effect of incoming carry at each digit | Changed conditional routing into the L2 attention receiver |
| Generate | L1 output and MLP-down writes and L2 value reads at the corresponding E operand | The group changes absolute carry with the input carry held at zero. Full evidence at digits 2, 4 and 5 | Generation contribution enters the archived receiver at digit 2 and the extended query group at digits 4 and 5 |
| Conditional combination | Transit keys and source-dependent values in native attention | The archived finite factorial intervention shows an interaction at the same-layer attention output | Conditional carry effect at the overflow query |
| Multi-transit precedence | Independent lower and higher operator edits | The tested higher kill requires a non-key content edit to take precedence over lower generate. The physical aggregation site remains unresolved | Correct joint digit for both carry states and both tested higher-kill motifs |
| Receiver and MLP relay | L2 output writes at query token 12 and downstream L2 MLP preactivation | Blocking and replay establish joint group effects. The added O510 and O117 operators have finite effects into MLP-up 475 | Overflow-digit preference and exact argmax over digits zero through nine |

Each node is a model-specific operator or group. The exact physical
coordinates and gate, input, coefficient and write statistics are in
[operators.csv](results/operators.csv). The supported finite edges
are conditional on their measured states. Individual group members may
have different roles than the group intervention indicates.
[edges.csv](results/edges.csv)

## Artifacts

- [Circuit diagrams](results/circuits.pdf), [coverage matrix](results/coverage.csv)
  and [effects](results/effects.csv).
- [Exact operator coordinates, finite probes, matched cases and logs](results).
- [Side-by-side dashboard source](../../multimodel_dashboard/src/workbench/SplitCarry.tsx).
- [Reproduction commands](REPRODUCE.md).
