# Can validated carry mechanisms improve native arithmetic?

**Amplification did not improve native exact-answer accuracy in the tested
models.** On 12,288 held-out carry inputs, the frozen α = 1.25 intervention
reduced M6 accuracy from 99.10% to 95.39%. It corrected 10 answers and
corrupted 466. The shared group preserved more exact carry answers than
either matched control, and M4 and M10 remained at ceiling. The experiment
establishes a difference in perturbation damage in M6. Its design leaves
an independent advantage of sharedness unresolved.

## Design and native headroom

The study uses the original ten nat_v1 source checkpoints and the
frozen seed-2 dictionary. All measurements use CPU inference.
Native headroom was evaluated by ordinary full-vocabulary argmax at
all six answer queries, including the overflow digit. No matrix
replacement enters the native score.

The discovery set has 1,024 and the held-out set has 2,048 fresh
examples per cohort. An input's carry length is the longest run of
sum-nine digits that actually transmit a live carry. The one-step
cohort contains at least one generate event and no active transit.
The one- through four-hop cohorts have that many active transits in
the longest run. The separately sampled mixed cohort has a generate
followed by a kill of a live carry. It can also contain active
propagation. All sampled identities are disjoint. Pooled scores
weight the six carry cohorts equally and describe this enriched
arithmetic test rather than the population frequency of carry types.

Native discovery identifies exactly one model with both an archived
validated shared sender and at least 20 carry-cohort errors. M6 has
44 errors in 6,144 carry examples, with 13 in the three-hop cohort
and 28 in four-hop. M1–M5, M9 and M10 are exact throughout discovery.
M7 and M8 have 3,828 and 4,027 carry errors respectively, alongside
unresolved longer carry pathways. The experiment therefore targets M6
and retains M4 and M10 as connected-circuit ceiling references.

Native confirmation results are below. Each category has 2,048 fresh
examples. Digit accuracy covers all six answer digits, including overflow.

| Model | No carry | One-step | 1 hop | 2 hops | 3 hops | 4 hops | Mixed | Exact | Digit | Overflow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |
| M2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |
| M3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |
| M4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |
| M5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |
| M6 | 0 | 0 | 2 | 5 | 39 | 63 | 2 | 99.226% | 99.871% | 99.428% |
| M7 | 43 | 65 | 1,438 | 1,849 | 2,048 | 2,048 | 286 | 45.752% | 80.894% | 81.627% |
| M8 | 39 | 49 | 1,654 | 2,036 | 2,048 | 2,048 | 318 | 42.857% | 78.600% | 81.961% |
| M9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |
| M10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100% | 100% | 100% |

The seven category columns count exact-answer errors. Exact, digit and
overflow percentages pool the seven categories. The CSV gives all
three accuracy measures by model, category and split. [Native audit](results/native.csv)

## Parametric intervention and controls

The shared intervention acts on the existing E1 sender coalition from
the causally validated three-hop pathway. At each named physical slot,
it adds (α−1) times the sum of its selected rank-one writes to the
native output. It uses the actual live projection input, the source
model's original factors and clean frozen recipient gate support.
The same batch partition and gates are used across intervention arms.
The hook receives only model inputs, fixed operators and the specified
scaling. An explicit α=1 test reproduces the native logits bit for bit
on every intervention batch.

The raw local candidate uses the same formula on the archived E4
one-step sender. It has a different arithmetic focus and token. Its
selected groups are candidates for model-specificity. The comparator
uses a random group at the shared sender's physical slots, with
matching size and discovery gate frequency. Its live write directions
are scaled, when available, to equal the shared arm's per-example
matrix and token update norms. A second control uses local candidate
directions under the same total root-summed-square update budget.
Realized match rates quantify cases where a control had no available
nonzero direction.

The grid α ∈ {0.5, 1.0, 1.25, 1.5, 2.0} is scored only on discovery.
The action-strength selector chooses the best exact-answer count among
strengths above one, with ties resolved toward the smallest strength.
It seals models, components, control IDs and strengths before opening
confirmation. Estimates resample paired inputs within fixed cohorts.
Primary paired superiority tests use Holm correction across all models
and the native, random and budget-matched local comparisons.

## Discovery strength screen

The smallest tested amplification, α = 1.25, gave the highest exact
carry accuracy among active boosts for every model and both formula
arms. M6 shared-arm errors at α = 0.5, 1, 1.25, 1.5 and 2 were
1,260, 44, 282, 941 and 3,049 of 6,144. All tested M6 boosts and
attenuation increased the discovery error count. M4 and M10 had
zero errors at 1.25. Every α = 1 hook check reproduced native logits
exactly. [Strength table](results/strength_screen.csv) · [Accuracy curves](results/accuracy.pdf)

## Frozen confirmation

Each row for M6 uses the same 12,288 held-out carry inputs. The
interval is a paired 95% stratified bootstrap interval for the change
from native exact-answer accuracy. Counts compare against native.

| Intervention | Exact answers | Exact accuracy | Change [95% interval] (pp) | Corrected | Corrupted | Propagated digit accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Native | 12,177 | 99.10% | — | — | — | 99.48% |
| Shared sender | 11,721 | 95.39% | −3.71 [−4.08, −3.38] | 10 | 466 | 99.09% |
| Matched random | 11,265 | 91.67% | −7.42 [−7.89, −6.95] | 3 | 915 | 99.48% |
| Local candidate | 10,272 | 83.59% | −15.50 [−16.11, −14.88] | 47 | 1,952 | 90.18% |
| Budget-matched local candidate | 8,877 | 72.24% | −26.86 [−27.60, −26.15] | 42 | 3,342 | 81.76% |

M6 errors rose from 111 to 567 under the shared boost, a **411% relative
increase** (paired 95% interval 332% to 516%). Three-hop and four-hop
exact-answer accuracy fell by 2.78 and 4.35 percentage points,
respectively. Across carry cohorts, the share of correct digits at
actual propagation destinations dropped by 0.38 points (95% interval
−0.47 to −0.29). On 2,048 no-carry inputs the shared boost corrupted
155 answers for a −7.57-point change (95% interval −8.74 to −6.49).
Correct overflow predictions on all no-carry inputs coexist with these
lower-digit errors.

Every evaluated arm in M4 and M10 was exact on all 14,336 confirmation
inputs. Their relative error reductions are undefined at native ceiling.
The full tables include each model, cohort, exact, digit, overflow and
propagated-digit changes and the exact-prediction ledgers.
[Confirmation table](results/confirmation.csv) · [Paired estimates](results/summary.json) · [Raw ledgers](results/raw)

## What the controls establish

On M6 carry inputs the shared group retained 3.71 more percentage
points of exact-answer accuracy than the matched random group (95%
interval 3.14 to 4.26) and 23.14 more than the budget-matched local
candidate (22.34 to 23.89). Both superiority tests pass Holm
correction over the nine primary comparisons. The random and
budget-matched local total update norms were within 1% of the
shared norm on all 12,288 M6 carry inputs. On the propagated-digit
metric, the shared arm scored 0.39 points below the matched random
arm (95% interval −0.48 to −0.30). The shared boost also corrupted
more no-carry answers than the sampled random arm (155 versus 44).
The exact-answer advantage over controls therefore depends on both
the measured output and the tested cohort.

The local candidates lack the archived causal validation required
for a direct comparison of two equally well-established mechanisms.
The random comparison tests one frequency-matched draw per model.
Matching perturbation size leaves differences in operator direction,
causal importance and, for the local candidate, token and physical
projection. These data show that the choice of operator group matters
to perturbation damage. They leave sharedness beyond causal importance
unidentified. Scaling a causal carry sender at the tested dose also
changed outputs outside its intended arithmetic context, so the
experiment gives no evidence of selective capability enhancement.
Only M6 combined native headroom with the required causal evidence.
M7 and M8 had headroom but lacked an eligible shared sender, and
M4 and M10 could reveal damage at ceiling but had no errors to correct.
The intervention addresses one archived sender group on a single
frozen dictionary. The results bound this amplification method and
do not rule out other ways of modulating an arithmetic circuit.

## Earlier checkpoint feasibility

The local nat_v1 archive contains the ten final source weights and
alternative decomposition states. The source inventory found no earlier
nat_v1 weights with compatible seed-2 factors. The original handoff lists
smoke and smoke_v2 weights as placeholder CPU test checkpoints. The MPS
probe weights use the smoke population specification. These files lack
the source-weight provenance required for the frozen dictionary and
causal operator groups. Applying the existing factors to them would
change the meaning of the intervention. [Archived handoff](https://github.com/ntvinh2005/multimodel-ASPD/blob/c1ca51ed5a3bc3377ebcaabd15405e27762ca6d3/evaluations/minhdatle/toy_models/HANDOFF.md)

## Reproduction

[Protocol](PROTOCOL.md) · [Reproduction instructions](REPRODUCE.md) · [Checksums](results/SHA256SUMS)
