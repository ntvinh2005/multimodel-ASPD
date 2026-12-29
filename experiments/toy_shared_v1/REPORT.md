# Shared conditional carry transmission in nat_v1

The [seed-2 complexity and coverage follow-up](../toy_complex_v1/REPORT.md) extends these pathways across more models and all four transit positions.

On the repaired dictionary, **M6 and M10 passed all four tests on a
fresh holdout**. The recovered parameter pathways transmit an incoming carry
to the answer when the intervening digit sums are nine and suppress its
influence when the final transit sum is eight or ten. The initial repaired
dictionary test passed in M6 alone. Adding the archived downstream MLP
receiver resolved M10's two-hop blocking failure in the independent
follow-up. M3, M6 and M10 also passed all four initial contexts on dictionary
seed 2. All three models pass individual retention on that checkpoint, while
seed 2 still fails the all-model retention criterion because of M9.

## Computation and interventions

The target has three input conditions. At a transit sum of nine the output
carry depends on the incoming carry. At eight the output is zero, and at ten
it is one for either incoming carry. We test this dependency at answer digit 5
with one transit hop and at digit 6 with two hops. Both input carry directions
enter each condition. The carry-flip and same-carry sham each change one
source digit by one unit. All six matched operand sequences in each tuple
belong to the original confirmation split. Published canonical cases and the
new discovery cases are excluded.

Each sender is a coalition of native rank-one ASPD parameter operators applied
at the changed operand token. We insert the same coefficient update in the
propagating and off-state recipients, with shared sender gates frozen to the
intersection of their clean support and donor gates excluded. The full native
sequence then recomputes. At the answer query we intervene on selected
downstream coefficients under the recipient's clean gates. Clamping those
coefficients to their clean values tests how much transfer depends on them.
Replaying their endogenous responses with the sender edit removed tests causal
restoration of that transferred effect. We also measure clean-path ablation,
clean receiver restoration and off-state bypass replay.

Candidate selection only used the [earlier circuit study](../toy_distributed_v1/REPORT.md)
and discovery tuples at digit 4. Earlier contextual dependencies were scored
with the archived Equation 27, `E(b→a) = (∂e_a/∂e_b)e_b`,
at the physical operand and query locations. The finite ablation of two
selected edges per path is recorded separately. We froze each group and the
plan hash before making confirmation inputs. The [protocol](PROTOCOL.md)
specifies the unchanged decision rule, the comparisons to random and
irrelevant learned directions, the norm-matched controls and the uncertainty
calculation.

## Initial confirmation

Each entry reports the number of contexts that met every part of the frozen
criterion. There are 96 matched tuples per context and 384 distinct tuples
across the four contexts. The same contexts are evaluated in each model and
seed. Those repeated evaluations are paired and contribute no new inputs.

| Model | Seed 0, repaired | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| M3 | 0/4 | 0/4 | 4/4 |
| M6 | 4/4 | 3/4 | 4/4 |
| M10 | 2/4 | 4/4 | 4/4 |

All three seed-2 groups exceed their matched controls for transfer and receiver
replay. For example, at digit 6 with two transit hops and off sum eight, the
same sender edit produces these signed answer-digit logit effects. Brackets
give nominal 95% stratified tuple-bootstrap intervals.

| Seed-2 model | Propagating sender swap | Off-state swap | Blocked at receiver | Receiver replay |
|---|---:|---:|---:|---:|
| M3 | 34.35 [34.01, 34.66] | <0.001 in magnitude | 21.54 [21.04, 22.17] | 27.79 [26.51, 29.06] |
| M6 | 13.84 [11.20, 16.27] | 0.47 [0.26, 0.67] | 10.05 [7.10, 12.92] | 10.60 [7.70, 13.41] |
| M10 | 28.18 [27.54, 28.83] | 0.01 [0.00, 0.02] | 15.50 [14.62, 16.45] | 29.98 [29.20, 30.68] |

The seed-2 receivers are attention output coalitions at layers 2, 1 and 3
for M3, M6 and M10 respectively. M6's sender comprises first-layer keys
and values. M3 and M10 also use earlier MLP writes and later-layer values.
Their causal roles agree on the same carry dependency. The sender edit switches
the target preference when a carry can pass, the matched transit changes
suppress this response, and blocking and replay at the receiver respectively
remove and recover a carry-specific part of the effect. Receiver restoration
of the transferred effect is stronger than the norm-matched random replay
under the frozen rule. The graphs describe the measured causal roles of the
operator coalitions. They leave individual operators' arithmetic roles open.

On seed 0, the group from M6's earlier compact candidate that resolves this
effect is a six-component first-layer MLP read coalition. The earlier graph
started from an attention output root, and that root is a different candidate
from the MLP receiver identified by this test. M10's three attention output
components mediate 29–35% of its one-hop sender effect. They mediate only 15–18%
at two hops, so both two-hop contexts fail the 20% blocking criterion, despite
positive transfer and replay. On seed 1, M6 misses that same criterion in the
digit-5, off-sum-eight context. M3's single MLP receiver hypotheses on seeds 0
and 1 lack adequate downstream relay evidence. The seed-2 result shows that
the failure of those candidates leaves M3's native capacity for
propagation intact.

Clean path ablation and receiver restoration provide additional evidence.
On seed 2, clean ablation exceeds its norm-matched control in all four
contexts in M3 and M10 and at two hops in M6. Clean restoration exceeds its
matched control in all four contexts in the three models. Under the repaired
seed-0 M6 path, clean restoration exceeds its control only at two hops.
Pathway blocking establishes dependence of the transferred effect on the
tested receiver. Redundancy and routes outside that receiver remain possible.
Off-state replay sometimes bypasses the transit decision in M3 and M10.
The size and sign of that diagnostic vary across controls and dictionaries,
so the downstream placement of the entire receiver is unresolved.

## Fresh repaired-dictionary follow-up

After the initial attention receiver missed the two-hop blocking criterion,
we froze [one receiver extension](FOLLOWUP.md) before drawing another 384
matched tuples. It keeps M10's sender and three final-layer attention
outputs and adds six previously nominated MLP read operators at the same
answer query. The M6 comparator is unchanged. Both pass all four contexts.
Here are the two-hop measurements for the extended M10 path and the M6
comparator on those fresh tuples.

| Model | Off sum | Propagating sender swap | Off-state swap | Blocked at receiver | Receiver replay |
|---|---:|---:|---:|---:|---:|
| M6 | 8 | 11.10 [9.09, 13.04] | 0.60 [0.39, 0.82] | 9.27 [7.58, 11.01] | 7.95 [6.20, 9.80] |
| M6 | 10 | 14.72 [12.81, 16.70] | 0.32 [0.15, 0.49] | 8.19 [6.62, 9.83] | 7.80 [6.52, 9.21] |
| M10 | 8 | 30.72 [29.13, 32.33] | −0.001 [−0.006, 0.004] | 11.62 [10.41, 12.79] | 22.38 [21.65, 23.13] |
| M10 | 10 | 30.86 [29.41, 32.27] | 0.036 [0.029, 0.043] | 11.97 [10.90, 13.01] | 22.42 [21.76, 23.03] |

The archived M10 attention receiver alone mediates about five logits at two
hops in the fresh data. The added MLP cut accounts for another 6.53
[6.29, 6.78] logits with off sum eight and 6.24 [6.06, 6.43] with off sum ten.
Clamping the MLP during attention-only replay reduces transfer selectively by
4.48–5.35 logits across the four contexts. The MLP-only replay elicited by
the attention-only edit is conditionally sufficient at one hop. Its
specificity is negative at two hops, including −4.21 [−4.40, −4.04] logits
for off sum eight. Accordingly the combined receiver supports the two-hop
claim and the fully serial attention-to-MLP relay remains only partially
validated. Disrupting and restoring the joint receiver probe different
dependencies from the MLP-only replay.

The finite edge probes connect layer-3 attention output component 906 to
MLP up component 218 and gate component 786 at the query. Their signs agree
with the archived first-order edge in the propagating arm. At two hops and
off sum eight, the mean first-order and finite coefficient effects are
−2.35 and −3.38 for the up component and 2.29 and 3.82 for the gate component.
These are coefficient effects. They reveal candidate links carrying the
attention change into the MLP alongside the group-level blocking evidence.
The matched intervention determines the arithmetic role of each coalition.
Individual components can have mixed or redundant roles.

Clean joint ablation in the follow-up exceeds the norm-matched control in all
M6 and M10 contexts. Clean restoration in M10 exceeds its matched control in
all four contexts. M6 shows an advantage for clean restoration at digit 6
with off sum ten. Receiver replay of the transferred effect passes the
restoration criterion in both models at both lengths. The M10 extension
and the M6 repeat use fresh inputs and the same intervention rule. The
initial seed-0 failure for cross-model confirmation remains recorded.

## Interpretation and remaining limits

These experiments provide subset evidence for a shared conditional carry path
in independently trained transformers. The manipulation is tied to the truth
table of carry propagation and the receiver has a tested downstream causal
role. There is no alignment requirement for component IDs, layers or response
magnitude. Selective mediation can be represented by attention or MLP
operators in different dictionary decompositions.

The matched transit interventions do not localize the whole transit decision
to a specific operator. Native computation outside the edited groups remains
active, and receiver gates are fixed to each recipient's clean state.
The data support a conditional carry computation with recovered causal
pathways. They leave complete reconstruction of the carry algorithm, paths at
other digits and chain lengths, and necessity of each group member open.
Bootstrap intervals are nominal within the sampled depth and digit contexts.
Models and dictionaries are fixed checkpoints. There is no model-population
confidence interval.

The original single-feature Q1b AUROC remains 0.5375. Original Q1d remains
unresolved. The prior all-model seed-replication gate remains failed at
91.54% and 88.24% M9 retention on seeds 1 and 2. The selected models are
faithful on both checkpoints, and their targeted tests are informative within
that subset. This does not establish three-seed agreement for M3's mechanism
or complete circuit recovery across all ten networks. No source or dictionary
training took place.

## Evidence and reproduction

- [Machine-readable contrasts](results/effects.csv),
  [per-input results and sealed plans](results) and
  [component pathway diagrams](results/circuit_diagrams.pdf).
- [Exact commands and checkpoint provenance](REPRODUCE.md).
