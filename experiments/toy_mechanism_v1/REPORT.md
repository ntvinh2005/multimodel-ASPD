# Where the shared carry circuit computes conditional transmission

[The follow-up separates M4’s propagation and generation routes and tests precedence between two edited transits.](../toy_split_carry_v1/REPORT.md)

The seed-2 interventions localize **part of conditional combination to
native attention** in M2, M3 and M4. Independent rank-one key edits at a
transit operand and value edits at the units operand interact before the
attention output projection. M4 passes this test at all four transit
positions. M1, M3 and M10 have a carry-detection coalition that passes
at every position, and M4 has local transit-condition coalitions at
digits 2 and 5. M10 also passes that local test at digit 2.

No model has all three operations localized at every position. In
particular, these interventions leave the exact computation of the
propagate condition at some positions and its possible global
aggregation unresolved. The earlier four-hop pathways are the starting
point for this study and retain their original results.

## Factorial test

At the overflow query, fix three transit sums at nine. At the fourth
position use sums eight, nine and ten, each with a zero or one incoming
carry. Independently vary the native reads of a carry group at E1 and a
transit group at the edited operand, with clean recipient gates frozen.
The signed interaction is the change in the carry-flip effect caused by
the transit edit. In the reference arithmetic, the incoming carry
changes the answer at a sum of nine and loses influence at eight and ten.

Each transit position has 64 held-out tuples, 32 with D-only source edits
and 32 with E-only source edits. Twelve sequences in each tuple include
the six core cells plus source identity, same-class sum and same-sum
transit donors. The six core states, all shams and all discovery cases
use their original splits with disjoint canonical operand identities.
The report gives 95% paired tuple-bootstrap intervals. The
[protocol](PROTOCOL.md) records the 10% transfer, 20% blocking, 25% leakage
and matched control thresholds. Every result uses the existing seed-2
checkpoint on CPU.

## Causal localization by model

Each entry lists transit digits where the role passes in both off-state
comparisons. The combination column requires transfer, suppression of the
carry edit in the off state, matched controls, blocking and replay.
The attention column is a separate, strictly localized intervention with
only same-layer key and value edits.

| Model | Carry detection A | Transit condition B | Controlled combination at receiver | Combination localized within attention | Downstream MLP relay |
|---|---|---|---|---|---|
| M1 | 2, 3, 4, 5 | — | 3 | — | — |
| M2 | 3, 4, 5 | — | 3, 4 | 3, 4, 5 | — |
| M3 | 2, 3, 4, 5 | — | 2 | 2, 4 | 2, 3, 4, 5 |
| M4 | 3, 4, 5 | 2, 5 | 2, 3, 4, 5 | 2, 3, 4, 5 | 2, 3, 4, 5 |
| M5 | — | — | — | — | — |
| M6 | — | — | — | — | — |
| M10 | 2, 3, 4, 5 | 2 | 2 | — | 2, 3, 4, 5 |

At source token E1, the supported A groups respond to a threshold flip
when either operand is held fixed. They bound transfer for identity
edits, local sum edits that preserve the carry class, gate-only edits and
blocked branches. Clamping the attention receiver mediates the transferred
effect. These results localize a causal carry-detection channel to the
listed parameter operators. They leave the exact calculation inside an
individual source operator unresolved. The [operator table](results/operators.csv)
identifies every selected member by model, physical matrix, layer,
component ID and token, with measured input and coefficient RMS,
active gate rate and induced rank-one output RMS.

B is harder to localize. M4's groups at digits 2 and 5 and M10's group
at digit 2 pass the transit tests for both independent source states and
both off conditions, including reverse patches and the alternative
operand edit. At M4 digit 5, switching from sum nine to eight while
incoming carry is one shifts the overflow preference by 34.50 logits.
The reverse patch restores 34.59. Switching from nine to ten while
incoming carry is zero transfers 37.71 logits. The reverse patch
restores 36.30. Nonchanging-carry comparisons, the identity sham and
gate-only control are bounded separately. These results identify
condition-sensitive parameter groups and distinguish their causal behavior
from transport under an arbitrary operand edit. At M4 digits 3 and 4,
one same-sum sham condition exceeds the permitted leakage. At M2
digits 3 and 4, the strongest proposals transfer a change in a matched
context whose arithmetic output bit should stay fixed. These failures
limit claims of condition detection even when the downstream receiver
shows a sizeable interaction.

A single collective transit group was nominated from discovery for
M10. It fails the four-position confirmation. The corresponding
discovery proposals in the other models did not clear the selection rule.
The tested interventions vary one transit pair at a time while holding
three at nine. They leave the response to combinations of multiple
off states unresolved at the component level.

## Most localized path in M4

The strongest role alignment in the first study is M4 at transit
digit 5. Layer numbers below are one-based. Token positions are zero-based.
The complete list of candidate and supported operators for every model
is preserved in the [operator table](results/operators.csv) and each
model's [sealed plan](results/discovery/plan.json.gz).

| Stage | Physical projection and token | Component IDs | Causal role |
|---|---|---|---|
| Source value branch | Layer 2 value, E1 token 10 | 844, 731, 58, 261, 117, 1021, 532, 680, 141, 297, 658 | Carries the source flip in the restricted attention test |
| Transit key branch | Layer 2 key, E5 token 6 | 942, 680, 731, 348, 141 | Modulates the incoming value branch in native attention |
| Answer-query receiver | Layer 2 attention output, token 12 | 702, 755, 139, 693, 370, 918 | Blocking suppresses the conditional interaction and replay restores it |
| MLP relay | Layer 2 up at token 12 | 475, 713, 837 | Carries part of the receiver-mediated conditional response |
| MLP relay | Layer 2 gate at token 12 | 846, 837, 475 | Carries part of the same downstream response |

The source value and transit key edits enter separate projections in
the same layer at different tokens. Before the attention computation
they are independent additive matrix-output changes. A mixed response
in the physical input to the output projection therefore localizes
the interaction to this layer's native attention. At digit 5, the
restricted interaction in M4 is 8.00 [6.43, 9.59] logits in the
kill comparison with a zero-carry base and 34.53 [34.40, 34.65] with a
one-carry base. This does not require assigning the same arithmetic role
to a dictionary ID across physical matrices.

With the full A and B coalitions and a one-carry base, the kill
comparison gives an interaction of 36.05 [36.02, 36.07] logits. The
receiver clamp blocks 33.49 [33.42, 33.55] and replay restores 35.28
[35.11, 35.46]. The controlled interaction passes for both flip
directions and both off states. The two leading singleton transit probes
into one receiver have zero finite effect at the selected initial
base state. The group-level intervention and the within-attention test
support a causal dependency despite those null singleton probes.
Finite traces and their recipient state are archived separately.

## Fresh key/value routing and exact answer digits

The follow-up uses 48 new tuples at each transit position, keeping the
previously nominated operators fixed. It confirms the restricted
same-layer route at digits 3, 4 and 5 in M2 and at digits 2, 4 and 5 in
M4. M3's initial restricted route did not meet both off-state criteria
on the fresh inputs. The primary and fresh results are recorded
separately. Full receiver interaction still passes at all four positions
of M4 in the main study, while the fresh restricted test leaves the
earliest source of the interaction unresolved at digit 3.

At M4 digit 5, the full A and B edits yield the correct overflow digit
in 48/48 joint interventions for each incoming bit and each off
condition on the fresh holdout. Across the factorial cells the lowest
accuracy is 47/48, for a carry-only edit from a zero-carry base. The
output was evaluated by argmax across all ten digits. A finite
ablation verifies the link from layer-2 key 942 at token 6 to layer-2
attention output 702 at token 12. With source carry zero and transit
sum nine, its mean downstream coefficient effect is 0.04065 versus
the first-order estimate of 0.04146. The earlier full-coalition and
singleton readouts refer to different gate contexts. These measurements
give a connected **single-transit conditional subcircuit** for M4 digit 5
inside the four-hop task. The other transit positions still need the
same connected evidence.

The separate pre-query tests clamp native reads while preserving each
recipient's gate and replay reads into a recipient with frozen gates.
They also measure gate-only interventions and norm-matched directions.
No selected units-token group passes the full conditional interaction
criterion upstream of the query. The largest mean absolute read-only
replay is about 3.30 logits in M10. M4's chosen pre-query group's mean
factorial read replay stays below 0.001 logits in magnitude across
the eight conditions. These observations constrain the tested
representations before attention and leave alternative groups open.

At the receiver, the natural-cube replay under support shared by all
four compared inputs also fails its full decision rule. The independent
A and B interventions retain each clean recipient support and establish
the conditional interaction in the contexts listed above. Together
these tests show that availability of the relevant readout operators
depends on token context and their frozen gate support.

## Earlier operand routing into the transit keys

An additional fresh intervention localizes the D-input connection in M4.
At digits 2 and 5, the first-layer D-operand key 182 has a finite
dependency into second-layer E-operand keys 942 and 680. At digit 5,
ablating the D5 key changes the E5 key 942 read in the sum-nine,
zero-carry cell by −5.62 coefficient units on average. The analogous
finite effects at sums eight and ten are −0.04 and −0.53. The trace
also finds a route through layer-1 MLP down component 628 at E5 into
layer-2 key 680. In M10 at digit 2, candidate parents of the later
value branch include layer-2 gate components 198 and 427. Their finite
effects into layer-3 value 680 are 1.16 and 1.05 in the sum-nine,
zero-carry cell. These physical distinctions motivate the separate
role claims.

On 48 fresh tuples per tested digit, ablation of M4's D key 182
selectively reduces the factorial carry interaction. Clamping the
later transit keys to their intact coefficients rescues it. Every
row meets the paired disruption, restoration, replay and matched
control criteria. Units below are signed carry-interaction logits.

| Transit digit | Off sum | Interaction lost | Restored by E-operand keys |
|---|---:|---:|---:|
| 2 | 8 | 20.32 [16.42, 24.05] | 20.29 [16.37, 24.07] |
| 2 | 10 | 20.84 [16.85, 24.70] | 18.18 [14.70, 21.53] |
| 5 | 8 | 18.02 [13.56, 22.73] | 4.95 [3.50, 6.48] |
| 5 | 10 | 18.01 [13.55, 22.72] | 4.95 [3.50, 6.48] |

The early key reads the D operand before E is available. Its role is
operand routing. The later key coalition carries transit information
after both operands are in causal context. The rescue almost replaces
the lost interaction at digit 2 and recovers roughly 27% at digit 5.
The remaining digit-5 effect leaves other mediating routes open.
This directed test traces a causal input dependency without assigning
the entire equality calculation to a single key.

## Key-only checks at the remaining M4 positions

The narrower layer-2 keys show a different outcome for killing versus
generating a carry. On a fresh 48-tuple holdout at digit 3, the key-only
kill transfer is 37.12 [37.08, 37.16] logits, and reverse transfer
restores 19.04 [18.06, 20.03]. That comparison passes the full
transit-condition rule. The generate transfer is −1.16 [−1.18, −1.14],
so the same keys do not recover the independent generation response
there. At digit 4 the kill transfer is 36.78 [36.72, 36.84], but there
are only eight D-only transit edits in that comparison, below the
prespecified twelve-tuple requirement. The generate transfer is
−1.00 [−1.02, −0.97].

The narrower interventions can therefore suppress the incoming carry
while leaving the independent generate operation unresolved. The
broader original groups move the generate branch strongly and still
fail a matched identity bound. This pattern supports a routing role
for the tested keys and leaves open which additional parameter
components provide the generate-state response. It also rules out
treating a successful carry-kill test as validation of the entire
three-state transit function.

## Shared receiver IDs and distributed interaction

A receiver ID can play different roles across models or recipient
states. For the kill comparison with a one-carry base, component 139
blocks 18.58 [17.85, 19.32] logits of the interaction in M3 at transit
digit 2, 22.48 [22.35, 22.62] in M10 at digit 2, and 4.08 [3.73, 4.41]
in M4 at digit 5. Component 693 blocks 0.22, 4.17 and 2.13 logits in
those corresponding tests. Component 702 has zero singleton effect in
these three slices, although its finite coefficient edge can be active
in another carry state. The model-specific coalition is stronger than
its singleton cuts in some contexts. M4's receiver joint cut exceeds
the sum of its individual cuts by 21.97 [20.85, 23.13] logits here.
M3's corresponding excess is 0.10 [−0.33, 0.53]. The shared functions
are established by the interventions, with distributed and
single-component contributions distinguished.

## Artifacts

- [Component diagrams](results/mechanism_graphs.pdf) and
  [side-by-side dashboard source](../../multimodel_dashboard/src/workbench/CarryMechanisms.tsx).
- [Model-by-transit role decisions](results/localization.csv),
  [operator metadata](results/operators.csv), [finite edges](results/finite_edges.csv),
  and [paired effects](results/causal_effects.csv).
- [Raw held-out intervention and input records](results) and
  [exact reproduction instructions](REPRODUCE.md).
