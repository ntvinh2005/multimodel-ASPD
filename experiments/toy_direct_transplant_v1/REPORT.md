# Direct transplantation of the original nat_v1 carry circuit

**The original circuit produced a small, statistically supported carry
gain in seed 3003. The gain was below the prespecified capability
threshold and did not replicate.** Zero of three recipients met the
full criterion of at least a two-point carry gain with paired evidence
against native and matched random and preservation of no-carry accuracy.

The follow-up tests the frozen seed-3003 intervention against a scalar
overflow bias using matched arithmetic tuples. [Causal verification](../toy_transplant_verification_v1/REPORT.md)

## Donor eligibility and compatibility

The intervention uses **original nat_v1 M4**, not the later same-lineage
donors tested at `76afa52`. It uses the original seed-2 ASPD checkpoint
with SHA-256
`44adc9830ea03cef1271f8af8929b08c9abeca213263769993b607a984ae9e73`.
The archived M4 digit-5 mechanism has a connected, causally tested local
conditional-carry path. It maps units carry and the E5 transit state
through attention into the overflow query and an MLP relay. M10 has
independent connected-path evidence at digit 2. [M4 report](../toy_mechanism_v1/REPORT.md) · [Cross-model causal evidence](../toy_cross_model_v1/REPORT.md)

| Weak seed | Saved step | Hidden | Attention heads / KV heads | MLP | Layers | M4 | M10 |
|---|---:|---:|---|---:|---:|---|---|
| 3001 | 450 | 128 | 4 / 4 | 512 | 2 | Exact match | Third layer absent |
| 3002 | 500 | 128 | 4 / 4 | 512 | 2 | Exact match | Third layer absent |
| 3003 | 450 | 128 | 4 / 4 | 512 | 2 | Exact match | Third layer absent |

M4 and all three recipients share SiLU, the same Llama projection
conventions, vocab and 18-token arithmetic format. Each weak file and
its original trajectory snapshot match their archived digests. The M10
groups remain in the operator audit. They were excluded from inference
because the recipients lack its third layer. No training or recipient
decomposition was needed. [Compatibility audit](results/compatibility.csv) · [Checkpoint receipts](results/raw/provenance.json)

## Intervention

The **sender** arm uses the entire 24-member archived E1 group at
token 10. This is also the sender from the validated four-hop pathway.
The **connected** arm includes those operators, 18 E5 transit
operators at token 6, six conditional attention receiver operators at
token 12 and six query MLP relay operators. All 54 physical occurrences
are retained. The activated pathway was previously tested as a local
conditional circuit. Its archived independent-generate candidate with
an extended receiver is a separate intervention. [Four-hop evidence](../toy_complex_v1/REPORT.md) · [Exact component registry](results/operators.csv)

Inference adds `λ × Σ u(vᵀx)` to each native recipient matrix output,
where `x` is that matrix's live input. The recipient's native bias and
weights stay intact. The archive's learned reconstruction intercept
belongs to the full matrix, so it is absent from the component-level sum.
Support is **static** at the locked physical sites. The hook uses no
donor forwards, gating model, precomputed donor activations, or answer
labels. Native M4 scores the held-out reference separately. At λ = 0,
all compared recipient logits match exactly.

The random groups match the treatment's physical slots and rank-one
counts. Their live writes are rescaled per example to the corresponding
treatment norms. The raw and conditional norm-normalized forms use
λ = 0, 0.1, 0.25, 0.5 and 1.0. The normalized form uses discovery RMS
ratios to cap per-slot amplitudes without fitting a coordinate map.
The full rule and comparison thresholds were frozen before scoring.
[Protocol](PROTOCOL.md) · [Operator factor bundle](results/raw/operators.pt)

## Inputs and scoring

Discovery uses 512 examples per general cohort and 128 per local cell
from the archive's validation split. Confirmation uses 2,048 examples
per general cohort and 256 per local cell. Both operand orders must
lie in the historical confirmation split for each held-out example.
The splits and previously recorded inputs are disjoint. All models
receive the same inputs. Pooled carry covers 12,288 distinct inputs
across six separate cohorts and excludes the 1,536 local-cell cases.
The local cases vary the carry from units and the E5 operand sum
while keeping digits 2–4 at sum nine. Exact-answer accuracy requires
all six queries to be right. Carry-dependent digit accuracy covers
the query positions where allowing carry changes the correct digit.
[Native accuracy and errors](results/native.csv) · [Strength curves](results/accuracy_by_strength.pdf)

## Held-out results

Each comparison below uses 12,288 paired carry examples. Intervals are
paired 95% bootstrap intervals for exact-answer change versus native.
The asterisk marks the primary scope selected on discovery. Both scopes
were carried to confirmation using their own frozen strength. Positive
relative error reduction means fewer errors.

| Seed | Scope | λ | Scaling | Native → injected | Change [95% CI] (pp) | Corrected / corrupted | Matched random exact |
|---|---|---:|---|---|---|---|---:|
| 3001 | Sender* | 0.10 | Normalized | 39.63% → 39.65% | +0.02 [0.00, +0.04] | 2 / 0 | 39.64% |
| 3001 | Connected | 0.25 | Normalized | 39.63% → 39.52% | −0.11 [−0.28, +0.07] | 52 / 66 | 39.66% |
| 3002 | Sender | 0.10 | Raw | 46.45% → 46.32% | −0.13 [−0.23, −0.03] | 11 / 27 | 46.31% |
| 3002 | Connected* | 0.25 | Normalized | 46.45% → 45.76% | −0.69 [−0.97, −0.43] | 97 / 182 | 47.79% |
| 3003 | Sender | 0.10 | Normalized | 35.58% → 35.58% | 0.00 [−0.05, +0.05] | 5 / 5 | 35.59% |
| 3003 | Connected* | 0.10 | Raw | 35.58% → 36.32% | +0.74 [+0.53, +0.98] | 142 / 51 | 35.68% |

Original M4 answered all 15,872 confirmation problems correctly. The
recipient baselines above use the new input set and consequently differ
slightly from the historical holdout. The seed-3003 connected arm
outperformed its matched control by **0.64 points** [0.41, 0.87].
Both of its primary superiority comparisons pass Holm correction over
six tests. The edit reduced native carry errors by **1.15% relative**
[0.82%, 1.51%]. Its carry-dependent digit accuracy rose from 62.00%
to 62.88%, overflow accuracy from 71.58% to 75.46%, and propagated
digit accuracy from 28.75% to 30.77%. The exact no-carry score decreased
from 99.32% to 99.12% [−0.39, −0.05 points], with four previously
correct answers corrupted. The no-carry interval stayed within the
one-point tolerance.

The primary seed-3001 sender change remains compatible with zero.
The seed-3002 connected arm increased errors by 1.29% relative and
scored 2.03 points below matched random [−2.37, −1.71]. In that seed,
the matched random edit itself gained 1.34 points against native.
The primary no-carry exact changes in seeds 3001 and 3002 were
0.00 and +0.29 points. Across both scopes, 714,239 of 714,240 nonzero
confirmation slot magnitudes matched within 1%, and every nonzero
slot had an available random direction. Each scope triggered discovery
calibration because at least one unscaled write exceeded the recipient's
native output RMS. The largest ratio was 1.46 in seed 3003.
[Held-out paired intervals and metrics](results/confirmation.csv) · [Discovery tables](results/discovery.csv)

## Local conditional carry

On seed 3003, the raw connected edit increased overflow accuracy from
85.09% to 87.57% across the six local states, a +2.47-point change
[1.69, 3.32]. Matched random reached 85.74%. The gain concentrates in
the carry-present, sum-nine cell, where overflow accuracy rose from
27/256 to 70/256. Random reached 38/256. The paired differences are
+16.80 points [12.50, 21.48] versus native and +12.50 [8.97, 16.42]
versus random. The complementary zero-carry, sum-nine cell lost five
correct overflow predictions. Overflow predictions in the four kill and
generate cells remained exact. Two-hop exact accuracy on the separate
general cohort improved from 15.77% to 18.51% [+2.00, +3.56 points].
These state-specific measurements are secondary comparisons.

| Seed and frozen primary arm | Incoming carry | E5 sum | Native overflow | M4 injection | Matched random |
|---|---:|---:|---:|---:|---:|
| 3001 sender | 1 | 9 | 49.61% | 49.22% | 49.61% |
| 3002 connected | 1 | 9 | 59.77% | 53.52% | 73.44% |
| 3003 connected | 1 | 9 | 10.55% | 27.34% | 14.84% |
| 3003 connected | 0 | 9 | 100.00% | 98.05% | 99.61% |

The seed-3003 result is compatible with an improvement in carry
transmission. The opposite-state cost also fits a shift toward
predicting an overflow digit of one in sum-nine contexts. The same
pattern does not recur across recipients. The experiment establishes
an effect of static rank-one injection on arithmetic outcomes in one
recipient. It leaves successful transfer of the original conditional
computation itself unresolved. Architectural equality controls physical
compatibility. Independent training can still yield different internal
coordinates or missing supporting computations. Earlier causal
validation in M4 remains evidence about the donor's native computation.
[All local cell comparisons](results/confirmation.csv)

## Reproduction

The CPU run preserved the weak checkpoint files and effective tensors.
The independent readback verified 4,352 discovery and 15,872 confirmation
inputs, the archived identities, the absence of split overlap, the
operator bundle hash and all exact correction/corruption counts.
The baseline and λ=0 comparison used full-vocabulary logits.
[Verification receipt](results/VERIFICATION.json) · [Reproduce](REPRODUCE.md)
