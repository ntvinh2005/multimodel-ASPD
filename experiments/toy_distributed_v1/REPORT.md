# Distributed carry mechanisms in the existing natural population

See the [follow-up on conditional carry transmission](../toy_shared_v1/REPORT.md) for the subsequent targeted tests in M3, M6 and M10.

The repaired natural checkpoint supports distributed carry-sensitive parameter
effects. Under frozen recipient gates, several jointly intervened component
groups move the target digit preference more than the best discovery-selected
singleton and pass the matched controls. Effects are heterogeneous. The
strongest evidence for partial pathways comes from one-step carry in M5 and M9
and propagation in M10. M10 also meets the one-step partial criterion at both
held-out digits. The experiment leaves complete cross-model circuit
equivalence and original Q1 membership unresolved.

The study starts at [the earlier scientific report](../toy_completion_v1/SCIENTIFIC_REPORT.md).
The same ten frozen source networks, checkpoint, shared encoder and task are used.
No completed retention experiment was repeated on seed 0. The earlier Q1b
AUROC of 0.5375 and the failed original Q1 criteria stand independently.

## Design

The archived parameter edit subtracts each component's rank-one contribution
from its physical projection and recomputes later activations. A joint ablation
edits multiple such operators in one forward pass, with clean recipient gates held
fixed. Native-read transfer clamps model-specific read coefficients from changed
and same-carry donors. The gate-only comparison clamped the donor support with
the original recipient reads to detect arithmetic information carried by the
shared gate. The outcome was recipient versus counterfactual digit logit preference.

On propagation cases the control uses the same source digit edits with a single
matched blocker. The last transit sum decreases from nine to eight, which
prevents the carry from reaching the target. For one-step carry the direct
counterfactuals retain the archived same-carry donor. The blocked control changes
a more distant operand digit behind a killing pair. The one-step contrast
therefore does not isolate propagation while matching the source position as
the propagation contrast does.

Each function/model starts with archival candidate paths or a discovery-only
fallback when a prior root is missing. The new discovery sample contains 64
examples per arm at digit 4. It seals a compact coalition, the best discovery
singleton and the control identities before confirmation. Random learned groups
match matrix and component count. The irrelevant group uses low-association
learned operators forced onto the candidate supports. The norm control matches
matrix-local perturbation magnitudes token by token. The predeclared group
criterion requires positive 99% bounds on specificity, transfer against the
three control families, and ablation specificity including the norm comparison.
Distributed advantage additionally requires a positive difference from the
sealed singleton. This is a supplementary criterion. Intervals quantify
input-level uncertainty conditional on selected components and are unadjusted
across models and endpoints. See [the frozen protocol](PROTOCOL.md).

## What the interventions show

M6 propagation shows a group effect even though the earlier single-component
screen returned no root. Its 16-operator group moves the digit preference by
31.426 logits when a carry can reach digit 4 and 8.364 when the chain is
blocked. Specificity is 23.062 logits compared with 14.563 for the sealed
singleton and 32.057 for the 31-operator group. The compact effect is jointly
stronger than the singleton while falling below the sum of individual effects.
The signed interaction residual is −19.629 logits. This is compatible with
overlapping or saturating contributions. The experiment does not distinguish
redundancy of computation from saturation of the outcome in M6. The traced
attention branch itself has just 0.011 logits of blocking specificity and does
not account for the much larger group transfer, leaving the intermediate
computation unresolved.

M8's propagation group changes target preference by 0.003 logits when the path
is available versus 0.008 when blocked at digit 4. Its traced graph ablation
moves the preference by 3.132 versus 11.644 logits. The larger damage in blocked
cases and the near-zero native-read specificity support nonspecific perturbation
for this graph. An absence of every M8 propagation computation is unresolved.
M7 illustrates the danger of a significance-only membership cutoff. At digit 4
it passes the group rule with just 0.033 logits of native-read specificity,
compared with greater than 20 logits in several strong native reference models.
Its compact gate-only effect is about 3.049 logits there. The tiny native
effect may be graded and does not establish propagation circuit membership.

Fast restoration after an upstream edit is pathway evidence only where it shows
carry-specific effects against the blocker and norm-matched restoration.
For M5 and M9 the one-step paths meet the partial criterion at both digits
and the matching compact groups improve on the sealed singletons. Their
architecture differs. M5 uses same-layer attention operators, while M9 includes
earlier-layer attention and MLP operators and later reads. Each pathway explains
only a portion of the intervention response. Endpoint agreement under these
tests warrants a replication hypothesis, while unexpanded intermediate
dependencies and the one-step control's distance difference limit equivalence claims.

## Circuit dependencies and remaining attribution limits

For each root, context-wide E(b→a) was calculated using the archived
formulation. First-order scores propose dependencies and exact finite ablations
measure their realized effects. The graph traces earlier anchor positions
recursively, records stopping frontiers and identifies the answer-digit outcome.
The group tests lesion the upstream coalition and either restore or block the
downstream coefficients. The candidate graph also receives matched random,
irrelevant, and norm-matched component controls. Arrows to the answer endpoint
summarize a measured intervention across the candidate subgraph. The graph is
bounded and cannot certify that every route to the logit is included.

## Held-out attribution and interaction results

All comparisons below use 96 inputs per arm at digit 4. The last two columns
describe the primary group evidence and the partial graph criterion. Both
report conditional evidence. Native labels and attribution remain separate
in the JSON and CSV.

| Function | Model | Native reference effect | Singleton specificity | Compact specificity (95% CI) | Group advantage | Partial path |
|---|---|---:|---:|---:|---|---|
| one step carry | M1 | 36.335 | 13.140 | 14.556 [4.662, 23.814] | Unresolved | Partial |
| one step carry | M2 | 36.453 | 5.947 | 25.037 [23.111, 26.870] | Yes | Candidate |
| one step carry | M3 | 38.019 | 0.317 | 19.078 [10.048, 28.059] | Unresolved | Candidate |
| one step carry | M4 | 35.876 | 7.461 | 31.599 [30.029, 33.216] | Unresolved | Candidate |
| one step carry | M5 | 93.464 | 16.836 | 44.841 [38.487, 51.359] | Yes | Partial |
| one step carry | M6 | 53.983 | 9.356 | 28.494 [24.100, 32.666] | Unresolved | Candidate |
| one step carry | M7 | 25.234 | 4.651 | 11.086 [9.995, 12.219] | Unresolved | Candidate |
| one step carry | M8 | 24.045 | 0.549 | 4.744 [3.868, 5.626] | Unresolved | Candidate |
| one step carry | M9 | 29.932 | 2.834 | 19.343 [17.645, 21.062] | Yes | Partial |
| one step carry | M10 | 23.255 | 2.908 | 17.028 [14.148, 19.914] | Yes | Partial |
| carry propagation | M1 | 36.426 | 13.865 | 23.030 [12.346, 32.814] | Group only | Candidate |
| carry propagation | M2 | 36.560 | 5.880 | 21.252 [19.622, 22.869] | Yes | Candidate |
| carry propagation | M3 | 38.030 | 0.381 | 25.039 [16.287, 33.646] | Yes | Candidate |
| carry propagation | M4 | 33.407 | 4.963 | 35.504 [34.583, 36.413] | Yes | Candidate |
| carry propagation | M5 | 79.524 | 18.702 | 36.000 [30.609, 41.290] | Unresolved | Candidate |
| carry propagation | M6 | 43.432 | 14.563 | 23.062 [19.176, 26.825] | Yes | Candidate |
| carry propagation | M7 | Partial 0.197 | 0.019 | 0.033 [0.024, 0.043] | Yes | Candidate |
| carry propagation | M8 | Partial 0.104 | -0.005 | -0.005 [-0.017, 0.007] | Unresolved | Candidate |
| carry propagation | M9 | 26.914 | 6.117 | 32.316 [29.793, 34.827] | Yes | Candidate |
| carry propagation | M10 | 36.420 | 6.978 | 27.595 [26.302, 28.926] | Yes | Partial |

At digit 4, distributed advantage meets the compound criterion in 4/10
one-step cases and 7/10 propagation cases. The latter includes the tiny M7
effect. M2, M4, M9 and M10 meet the propagation advantage criterion in all
five measured contexts. M6 meets it at digit 4 and through transit length three
at digit 6. At length four its positive transfer remains measurable while the
full controls criterion is unmet.

M10 is the strongest propagation pathway in this set. It meets the partial
graph criterion at digit 4 and every tested length from one through four at
digit 6. At length four its compact read transfer is 24.046 logits versus 0.009
with the blocker. Blocking its downstream coefficients removes 10.141 logits
of upstream transfer versus 0.003 in the paired control. Restoration compared
with a norm-matched random direction is 6.058 versus 1.338 logits.
M1's propagation graph meets the partial criterion at length three only.
For one-step carry M5, M9 and M10 meet both the distributed advantage and
partial graph criteria at both digits. This strengthens the case for some
shared functional roles. The recovered circuits still have unexpanded
dependencies, and cross-model equivalence remains unresolved.

A positive interaction residual supports superadditivity of the finite output
effects. For example, M3's compact propagation effect is 25.039 logits while
the sum of its signed individual effects is −15.954. Its resulting interaction
is +40.993 logits, 99% CI [27.242, 55.204]. M5 and M6 have negative interaction
residuals. Sign opposition, saturation and overlapping component roles can all
contribute. Leave-one-out effects and cancellation gaps are published separately.
The compact propagation groups in M4 and M9 retain at least 90% of the broad
specificity at digit 4 under the held-out interval check. None of the
one-step groups meet that preservation criterion there.

Agreement with the independent native reference is graded. Across the same ten
models, descriptive Spearman correlations for compact, broad and singleton
read specificity are 0.697, 0.673 and 0.527 for one-step carry and 0.430, 0.564
and 0.721 for propagation. Gate-only correlations are 0.103 and −0.055.
Under this intervention the compact propagation scores better separate M7/M8 in
absolute scale than a binary significance rule can, but their ordering among
the stronger models agrees less closely with the native reference than the
singleton ordering. Each intervention has its own effect scale and ten networks
are too few for a population-level ranking claim.

## Replication and reproducibility

Three existing two-site `pop_v1` dictionaries provide prior controlled evidence
for group ranking (AUROC 1.0 for both functions on each seed). Their failed functional-retention criteria limit what those
scores establish. They cannot serve as independent seeds of the repaired
four-site `nat_v1` decomposition.

Both additional natural dictionary seeds completed training, retention testing
and all 70 held-out causal evaluations. Slurm recorded exit code 0:0 for both
jobs. Seed 1 ran for 1h50m13s and seed 2 ran for 1h50m34s. Seed 2 started two
seconds after seed 1 ended. Each used one B200. The runtime checkpoint hashes
match their recorded receipts.

| Seed | Slurm job | Models with at least 95% retention | Mean retention | M9 retention |
|---|---|---:|---:|---:|
| 1 | 57295486 | 9/10 | 98.09% | 91.54% |
| 2 | 57295487 | 9/10 | 97.99% | 88.24% |

Retention uses the unchanged 95% threshold on 4,096 confirmation inputs per
seed. M9 alone misses it in both seeds. Neither new checkpoint qualifies for
the prespecified seed-level comparison. The faithful-seed agreement
denominators are therefore zero. Per-model effects from these two checkpoints
remain available as diagnostics. No new M9 refit was applied.

M10 has the most consistent propagation result. At digit 4 its partial
pathway and distributed advantage criteria pass in all three seeds. Compact
native-read specificity is 27.60, 23.58 and 32.86 logits for seeds 0, 1 and 2.
At digit 6, seed 1 meets the partial pathway criterion through chain length
four. Seed 2 meets it through length two and misses it at lengths three and
four. M6 repeats the digit-4 group advantage with 23.06, 23.04 and 24.30 logits
of specificity. Its partial pathway criterion passes only in seed 2 there.
The one-step pathway criteria for M5, M9 and M10 vary by seed and digit.
These measurements support recurring model-specific effects. The full
faithfulness requirement, complete cross-model circuit equivalence and the
original Q1d remain unmet or unestablished.

[Completed job receipts, held-out effects and training logs](results/replication_complete).

The seed-0 CPU study completed 70 held-out model-context evaluations and
produced 20 recursively traced candidate graphs and 188 finite edge checks. The strict sampler exhausted
its initial search budget on the rare four-transit cases. Recovery preserved 60
effect files byte for byte, replayed the deterministic input stream, and reached
the same sample size at length four by extending the sampler budget. Discovery
and the original confirmation use revision
`87bfd144c99b66cb0442891702961d10ac1a40d3`. Recovery uses
`08da85ea4a2fa2a72827f0928ec99896e35ff37b`. The seed jobs pin
`bde95c6887daeef52c61e6e9b14434312fe9e2e3`.

[Model and context CSV](results/model_effects.csv) ·
[Full statistics and graphs](results/summary.json) ·
[Candidate circuit diagrams](results/candidate_graphs.pdf) ·
[Held-out read transfer figure](results/held_out_read_transfer.svg) ·
[Reproduction instructions](REPRODUCE.md).

The arithmetic workbench route `?toy-completion` includes the new group and
circuit evidence. The source and packaged frontend are available in this
repository. TypeScript, the production build, 79 frontend tests and the local
HTTP asset check passed. The CPU regression suite passed 26 tests.
