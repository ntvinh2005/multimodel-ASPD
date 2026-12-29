# Final M4 E5 key/value component test

The compact E5 extension reduced squared key and value write error by
64.62% and 46.08% on held-out inputs. Exact overflow fell from 57/256
under the archived circuit to 36/256 under the extension. The extension
recovered one higher-kill context and failed all seven higher-generate
contexts. The candidate failed the confirmation gate, so the archived
circuit and its 2,297/2,592 exact outputs across 162 logical cells remain
the final result.

## Frozen candidate and confirmation

The eight hard cells independently vary the initial carry and sums at
digits 2–5. Their arithmetic-decisive position is E5. We used that
oracle to restrict the diagnostic and nomination to the single E5
physical site. The candidate attaches to an E5 edit at token 6
regardless of the final arithmetic outcome.

On 256 fresh discovery tuples, the rank-one selector takes independent
E5 donor native-read changes with frozen recipient support. It ranks
the available L2 operators by reduction in squared distance to the
native joint K/V target. The greedy rule adds no more than six
operators per projection and preserves every learned coefficient
and direction. The resulting tested coordinates are:

| Projection | Added component IDs, all L2 at token 6 |
|---|---|
| Key | 297, 1021, 58, 844, 555, 350 |
| Value | 844, 731, 141, 555, 663, 680 |

Selection froze before drawing 256 new confirmation tuples. Every
case has the same arithmetic target for its archived, extended,
native and control predictions. Each logical cell has 32 tuples.

| E5 state | Native joint target | Archived circuit | Compact extension |
|---|---:|---:|---:|
| Generate, seven cells | 224/224 | 50/224 | 4/224 |
| Kill, one cell | 32/32 | 7/32 | 32/32 |
| Total | 256/256 | 57/256 | 36/256 |

The added signed target contrast is −0.44 [−0.82, −0.10] logits.
The extension also falls short of the random learned-write control by
2.90 [2.53, 3.33] logits. It exceeds the irrelevant and Gaussian
norm-matched write controls in the paired logit contrast. Receiver
blocking removes a positive contribution in part of the sample.
These causal effects coexist with failure of exact composition.

The higher-kill result has independent causal support for incoming carry
one and transit sums (9, 10, 9, 8) at digits 2–5. Native ablation
of the added group changes exact correctness from 32/32 to 0/32 in
that cell. Restoring the selected query reads recovers 32/32, while
norm-matched restoration recovers 0/32. At the receiver, L2 E5 V
c844 has a finite edge into L2 O c117 at overflow query token 12.
The finite read changes average 0.0455 in the tested generate cell
and 0.1055 in the tested kill cell. L2 E5 K c297 has a smaller
finite edge into the same receiver. These results establish a role
for the tested group in this kill context.

## What accounts for the native K/V discrepancy

The physical comparison uses the actual L2 matrix input after
upstream component edits, the write after the ordered E5 clamps,
and the write of the true native joint input. We telescope their
difference using the archive's unit write directions, learned
native reads and bias. The signed energy share is the component of
each term along the total discrepancy, divided by squared total
discrepancy. Shares sum to 100% with cancellation. They measure
alignment in K/V space.

| Paired held-out term | Key RMS | Key signed share | Value RMS | Value signed share |
|---|---:|---:|---:|---:|
| Unselected independent-donor writes under frozen support | 0.708 | 84.11% | 0.352 | 58.49% |
| Change from independent to joint donor reads | 0.0040 | 0.02% | 0.0027 | 0.03% |
| Donor gate-support change | 0.585 | 30.73% | 0.538 | 69.02% |
| Differential reconstruction residual | 0.494 | −14.86% | 0.409 | −27.54% |
| Total physical discrepancy | 0.700 | 100% | 0.375 | 100% |

The accounting closes within 4.8 × 10⁻⁷. Unselected operators
and different support both contribute substantially. The two
donors' read difference at E5 is small. About 49.5% of the active
joint-donor features are off under the archived recipient support.
Even a free-coefficient fit using every frozen active write
direction leaves 35.3% of the key gap and 44.7% of the value gap
in vector norm.

Absolute reconstruction RMS under native joint support is 0.039
for keys and 0.028 for values. In the already edited recipient
with its frozen support it is 0.493 and 0.410. The large
reconstruction discrepancy is concentrated in that edited state.
Its signed term partly cancels the other terms, so aggregate RMS
alone cannot identify the cause of the arithmetic error.

## Replay and context dependence

| Held-out diagnostic | Exact overflow |
|---|---:|
| Native joint K/V at E5 in a clean recipient | 256/256 |
| Native joint K/V at E5 over the archived component edits | 156/256 |
| Native independent E5 donor K/V over the archived component edits | 157/256 |
| All independent-donor component writes with frozen support | 206/256 |
| All joint-donor component writes with frozen support | 208/256 |
| All joint-donor component writes with donor support | 232/256 |

Full native replay establishes that E5 K/V can carry the correct
precedence signal through attention in a clean recipient. Even
the exact native E5 K/V write leaves 100 failures when the other
archived component edits remain active. Thus other edited branches
also affect composition. The all-write interventions expose how
support and the unselected terms change this response. Their replay
uses the indicated diagnostic donor, with no learned compact circuit
or independent arithmetic computation inferred from those counts.

The single candidate and confirmation round are complete. The 95%
per-cell floor was met in one of eight cells, and the signed contrast
and random learned-write control also failed. The conditional full
162-cell rerun was therefore left closed. The final graph retains the
archived circuit as the broadest supported circuit and records the
newly established E5 kill effect and the unresolved generate/composition
gap separately.

[Circuit diagrams](results/circuit.pdf) · [Exact counts](results/exact.csv) · [Residual accounting](results/residual.csv) · [Raw results](results/raw) · [Reproduction](REPRODUCE.md)
