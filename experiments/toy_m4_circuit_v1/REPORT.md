# M4 four-hop carry circuit

[Final E5 experiment](../toy_m4_decisive_v1/REPORT.md) · The frozen extension passed the single higher-kill cell and failed the overall confirmation. The archived four-hop result below remains in force.

M4 now has validated independent generation at all four transit
positions. The earlier D4 operand route now passes both generation and propagation mediation.
The recovered K/V signals combine in L2 attention at the
overflow query. The independent component edits reproduce 2,297 of
2,592 held-out exact outputs across all 162 arithmetic state cells.
Residual errors under mixed kill and generate states prevent a complete
four-hop component-circuit claim.

## Digit-3 carry generation

The expanded E3 generator passes the original exact and causal tests on
64 fresh tuples. It adds L1 MLP-down c110, c955, c1016 and c597 at token
8 to the archived generator. The independent discovery comparison had
61/64 exact digits for the original group and 64/64 for the extension.
The tenth percentile of the digit-one logit margin rose from 3.73 to
17.06 logits, with a paired 95% lower improvement bound of 7.83. The
previous 60/64 and 43/48 outcomes retain their original status.

On confirmation the generation increment exceeds the key-only edit by
37.26 [36.94, 37.51] logits, and blocking the archived receiver removes
35.86 [35.57, 36.10] logits. Restoring that receiver following generator
ablation recovers 29.89 [29.06, 30.67] logits. This establishes an
independent generation path from E3 into the overflow receiver. All
intervals are paired bootstrap 95% intervals unless specified otherwise.

The original generator's three misses on the new discovery set become
correct when replacing either the full L2 E3 key or value output. The
paired replacement of both projections brings the margins close to
native. The learned extension repairs the same cases through added
upstream rank-one writes, so the prior readout can express the result
when it receives adequate transit information. The separate individual
arithmetic roles of the four added writes remain open.

## Source carry at digit 2

The frozen E1 source group transfers and reverses the units carry on
64/64 held-out tuples in both directions. Its mean transfer is
35.92 [34.91, 36.78] logits for 0→1 and 36.08 [36.06, 36.10] for
1→0. Blocking the archived query receiver removes 30.29 and 33.56
logits, respectively. The weak point is the 0→1 transfer in the
matched sum-eight context. The leakage is 8.24 [6.35, 10.23] logits,
and the margin below the allowed fraction is 0.74 [−1.22, 2.57].
The original source specificity criterion remains unresolved. Removing
the source group's L2 key operators reduced the worst mean discovery
criterion from 0.11 to −0.10 logits, so that bounded partition did
not advance to confirmation.

## Earlier operand at digit 4

The intervention on L1 key c182 at D4 (token 1) establishes a causal
route into the established E4 keys and L2 values at token 7 for
independent generation. Ablation reduces exact generated overflow from
64/64 to 36/64. Restoring the downstream coefficient group recovers
64/64. Norm-matched restoration recovers 36/64. The signed generation
contrast drops by 15.06 [11.37, 18.90] logits, and restoration recovers
9.05 [6.94, 11.23].

The same intervention reduces the propagation contrast by 21.16 logits
against sum eight and 21.14 against sum ten. Restoring the selected E4
group recovers about 3.08 logits in each comparison. This falls below
the inherited 20% restoration control.

An independent follow-up restored the same E4 group plus the established
L1 E4 O c146 write and MLP-down c1016, c955, c85, c212, c965, c597,
c697 and c606 at token 7. On 64 fresh tuples the two restoration
effects are 8.14 [6.40, 9.79] and 8.13 [6.39, 9.78] logits, about 40%
of the corresponding losses. Both comparisons pass the original controls.
Finite probes verify dependence from D4 L1 K c182 to E4 L1 MLP-down
c212, c1016 and c965. Their expression is state-dependent. At native
sum ten the c212 coefficient changes by 0.91 on average under the
upstream finite subtraction.

## Global aggregation at the L2 overflow attention query

We measured every combination of sums 8, 9 and 10 at digits 2–5
with both incoming carry states. Each of the 162 logical cells has
16 fresh tuples. In each tuple, the joint edit uses one matched
donor per changed position and a separate units donor. The true
native joint target stays in the archived confirmation split.

| Physical or component intervention | Exact overflow on 2,592 inputs |
|---|---:|
| Native joint counterfactual | 2,592 |
| Independent ASPD component edits | 2,297 |
| Component edits with kill content omitted | 1,938 |
| Transit-key edits with the units branch | 1,309 |
| Replay edited K and V at the edited E tokens | 2,297 |
| Replay edited attention output | 2,297 |
| Block the whole L2 attention output at the overflow query | 1,280 |
| Block the selected query receiver | 1,819 |
| Replay the selected query receiver | 2,044 |
| Replay the selected MLP relay | 1,768 |
| Ablate the decisive branch on the native joint input | 1,346 |
| Norm-matched lesion | 1,955 |
| Random learned-direction lesion | 2,008 |
| Irrelevant learned-direction lesion | 2,152 |
| Restore the selected receiver after native lesion | 2,498 |

Independent component edits meet the established exact floor in
124 of 162 cells. Aggregate exact accuracy is 88.62% [87.38%, 89.85%].
Accuracy across mixed kill/generate states is 1,308/1,600. The single
off-state tests and the joint same-class off-state tests total 960/960.
The all-propagate tests total 29/32. Each reported count uses the
same input tuples for all intervention rows.

On cells whose edited arithmetic target differs from the recipient,
the independent component path accounts for 86.94% of the native mean
signed overflow contrast. It produces 31.35 [30.93, 31.77] logits,
with 36.06 [36.05, 36.06] logits for the native target. The full
attention-output block removes that transfer. Replaying K alone or V
alone gives 1,288/2,592 and 1,299/2,592, respectively. Joint replay
of those signals at the edited E tokens gives the same exact output
as the component intervention. This localizes the recovered
aggregation to native L2 attention at token 12. The selected query
and MLP components mediate substantial portions of that effect.
The physical projection diagnostics leave open how the residual
native contributions are implemented.

The source-to-query dependencies are consistent with parallel
aggregation. Editing earlier E tokens changes the K/V signals
available at the single overflow query. The matched replay
demonstrates this dependency without assuming intermediate carry bits
pass serially between transit positions. The state-specific finite
edges include L2 E4 value c58 at token 7 into L2 query O c117 at
token 12 in the mixed digit-2 kill and digit-4 generate state.
L2 E5 value c58 feeds O c117 under both kill and generate contexts,
with different signed effects across those states. At the query,
O c117 has a finite edge into MLP-up c475 in the tested digit-5
generate context.

### Precedence inside the recovered path

For lower digit-2 generation and higher digit-4 kill, the paired
component edits achieve 32/32 exact outputs in each factorial arm.
The lower generate response falls from 21.32 [20.34, 22.37] logits to
2.47 [1.20, 4.15] when the higher kill is present. Blocking the
query receiver removes 17.85 [16.14, 19.33] logits of the interaction.

The broader digit-3 generate and digit-5 kill comparison includes
96 tuples spanning additional lower states. The three isolated
factorial arms achieve 96/96 exact each. The jointly edited cell
achieves 36/96, and its signed precedence interval crosses zero
(−0.94 [−4.78, 2.83]). This failure remains visible alongside the
original two-transit result in which the higher kill was recovered.
Different non-nine positions can combine correctly in isolated
contexts and fail under independent edits with other transits
already changed.

## Component path and remaining dependencies

| Node group | Physical input | Supported computation and destination |
|---|---|---|
| Earlier operand | L1 key c182 at D4 token 1 | Supplies a causal input to generation and propagation at token 7. Propagation restoration includes the earlier E4 L1 writes. |
| Source carry | Archived L1 writes, L2 keys and values at E1 token 10 | Supplies both directions of the native units-carry contrast at the overflow receiver. Sum-eight specificity at digit 2 remains incomplete in the primary run. |
| Local propagate | L2 key operators at E2–E5 tokens 9–6 | Changes propagation sensitivity at all four transit positions. |
| Local generate | L1 attention and MLP writes and L2 values at E2–E5 tokens 9–6 | Supplies independent generation at all four transit positions, including the confirmed E3 extension. |
| Kill-state contribution | The same selected local non-key groups read from matched sum-eight inputs | Changes individual and mixed-context overflow. The exact function of each member and some combined states remain unresolved. |
| Global combination | Native L2 attention from the edited E-token keys and values into the query at token 12 | Combines competing position signals. Physical replay preserves the recovered candidate outputs. The groups leave residual errors in mixed states. |
| Attention receiver | L2 output components at token 12, including c702, c139, c693 and the extended O group | Transfers and mediates the candidate overflow signal and restores most native predictions after branch lesion. |
| MLP relay and overflow | L2 up/gate components at token 12 | Relays part of the query effect into the exact overflow digit among ten output classes. |

[Exact operators](results/operators.csv) · [Finite edges](results/edges.csv) · [Circuit diagrams](results/circuit.pdf) · [Logical-state results](results/cells.csv)

## Targeted hard-cell confirmation

The four worst mixed cells for each incoming carry state define a
separate diagnosis. On independent discovery inputs, neither dropping
the upstream writes nor adding recurring peer K/V components improves
the worst-cell exact count. The original groups win the frozen rule.
The 256 new confirmation tuples give the following results.

| Intervention in the eight selected cells | Exact overflow |
|---|---:|
| Native joint counterfactual | 256/256 |
| Independent selected component edits | 76/256 |
| Same selected components with a true joint donor | 77/256 |
| Native E-token keys alone | 32/256 |
| Native E-token values alone | 23/256 |
| Native K and V at the arithmetic-decisive E token alone | 256/256 |
| Native K and V at all E tokens | 256/256 |
| Block the selected receiver during the independent edits | 256/256 |
| Ablate the decisive branch on the native input | 128/256 |
| Restore the selected receiver after that lesion | 256/256 |
| Norm-matched receiver restoration | 128/256 |

The decisive-token probe identifies the highest non-nine transit
using the known arithmetic of the tuple and takes its K/V projections
from the clean native joint donor. Both signals together are sufficient
to correct every sampled hard case through native attention. Whole
projection replay supplies the missing native contribution. A joint
donor restricted to the selected rank-one writes repairs only one
additional prediction in aggregate. The missing signal is therefore
localized to the decisive token's native K/V contribution in these
contexts. The selected coordinates and frozen support do not recover
that contribution adequately. The probe leaves open how the original
network forms all of the decisive token's reads.

In these hard cases the selected receiver carries the incorrect
effect of the independently edited inputs. Holding it at the recipient
coefficients recovers every digit. The same receiver recovers every
digit lost after ablating the decisive group in the true native
context. This state dependence explains why a positive component-level
necessity and restoration test can coexist with failed composition.

A complete M4 circuit still requires a component account of the native
mixed-state K/V signal at the decisive digit and digit-2 source
specificity. The report and dashboard preserve the full-state and
targeted results independently.

[Protocol and run commands](REPRODUCE.md) · [Checkpoints, logs, matched inputs and validation results](results)
