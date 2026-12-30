# Final shared arithmetic circuit study

**M4 and M10 implement the same local conditional carry function with
causally connected parameter groups.** M10 is newly confirmed at digit 2
and M4 provides the previously confirmed digit-5 reference. The models
route the function through different physical layers and groups. Shared
source and propagation roles extend to five models. Independent local
carry generation extends to four. The result establishes functional
sharedness in measured contexts. The complete four-position component
circuit remains unresolved.

The subsequent CPU study tests whether amplifying the archived carry
sender changes native arithmetic accuracy on fresh inputs.
[Arithmetic amplification study](../toy_amplify_v1/REPORT.md)

## Scope and evidence levels

Ten independently trained addition transformers form the nat_v1 population.
The final comparison uses the existing shared dictionary at seed 2. It
reuses M4 as a published functional reference and adds one bounded
cross-model round in M1, M2, M3, M5, M6 and M10. M7, M8 and M9 retain
their previously measured status. The role labels compare causal
functions across models even when physical projections, layer indices
or component groups differ.

The earlier pathway ladder established source-to-query carry transmission
with blockers distributed over the intervening sums. It asked a different
question from exact recovery of a connected local computation. These
historical seed-2 pathway results remain part of the final study.

| Pathway | Models with archived causal validation |
|---|---|
| Two-hop | M1, M2, M3, M4, M5, M6, M10 |
| Three-hop | M1, M2, M3, M4, M5, M6, M10 |
| Four-hop | M1, M2, M3, M4, M5, M10 |
| Four-hop with validated downstream MLP relay | M2, M3, M4, M5, M10 |

M6 has partial four-hop evidence. M7 has partial conditional evidence,
and M8's tested three- and four-hop paths remain unresolved. Their weak
native causal effects leave open partial or alternative computations.
M9 retains 88.24% on the seed-2 checkpoint and fails the faithful-path
threshold. The historical repaired checkpoint reported in the first
study is a separate checkpoint. Its retention and original failed Q1
benchmarks remain archived. [Pathway report](../toy_complex_v1/REPORT.md) ·
[Original attribution report](../toy_completion_v1/SCIENTIFIC_REPORT.md)

## Common experiment

The six priority models share 24 discovery and 48 confirmation tuples
at each of digits 2–5. Source flips balance the two changed operands.
Each tuple compares both incoming carry values at transit sums eight,
nine and ten, while the remaining three transits have sum nine. The
same inputs across models support paired comparison. Confirmation uses
192 distinct tuples shared across models, yielding 1,152 model–tuple
measurements before counting the separate interventions.

One frozen plan selects only from archived physical candidate groups
and bounded peers for missing MLP relay candidates. The interventions
use the original model-specific rank-one writes, native reads and
frozen recipient gates. The factorial tests require both carry
directions and both off-state contrasts. Role tests include identity
and same-class controls, matched direction controls, and query
blocking and replay. The independent-generate role includes a 95%
exact output-digit floor. The full factorial exact criterion also
requires 95% separately in every edit arm. Equation 27 ranks the
fixed contextual edges, and finite ablations measure downstream
changes under the exact recorded input state.

The connected conditional label requires supported incoming carry,
propagation condition, receiver combination, MLP relay and exact
overflow in one model and transit context. The connected split
label also requires independent generation through the receiver
and successful native restoration. Report both these compound
labels and the evidence for each role. [Protocol](PROTOCOL.md)

## Largest supported role subsets

The first column below lists passing transit digits. Fresh rows use the
identical role tests and confirmation cases. The M4 row uses the closest
published role evidence and keeps its original tested contexts.

| Model | Incoming carry | Propagate condition | Independent generate | Generate to receiver | Conditional combination | Same-layer attention | Receiver to MLP | Exact connected conditional |
|---|---|---|---|---|---|---|---|---|
| M1 | 2–5 | 3 | — | — | 3, 4 | 4 | 2–5 | — |
| M2 | 3–5 | 2, 3, 4 | 2 | — | 3, 4 | 3, 4, 5 | — | — |
| M3 | 2–5 | 2, 3 | 2, 3 | 2, 3 | — | 2, 4 | 2–5 | — |
| M4, published reference | 3–5 | 2–5 | 2–5 | 2–5 | 2–5 | 2, 4, 5 | 2–5 | 5 |
| M5 | — | — | — | — | — | — | — | — |
| M6 | — | — | — | — | — | — | — | — |
| M10 | 2–5 | 2, 4 | 2, 3, 4 | 2, 3, 4 | 2 | — | 2–5 | 2 |

Across these results, the largest incoming-carry and propagate-condition
subsets contain **M1, M2, M3, M4 and M10**. All five pass incoming carry
at digit 3. Four pass propagation at a common transit, for example M2,
M3, M4 and M10 at digit 2. The propagation test identifies an operator
group that changes whether the incoming carry is transmitted, including
reverse and sham controls. The stricter older three-state transit-class
test adds both carry classes and operand-specific controls. It passes in
published M4 digits 2 and 5 and published M10 digit 2. No fresh group
passed all of that older test's constraints in this round.

The largest independent-generation subset is **M2, M3, M4 and M10**,
all at digit 2. The generator-to-receiver connection passes in M3,
M4 and M10 there. M2's generator produces 48/48 exact overflow digits
and a 37.25 [37.19, 37.32] logit increment. Its archived query receiver
blocks 7.28 [6.85, 7.73] logits, leaving the lower bound below the 20%
mediation requirement. The generation role therefore survives while
that downstream connection remains open.

The common digit-4 same-layer attention result includes **M1, M2, M3
and M4**. The full factorial receiver-combination test passes in M1,
M2, M4 and M10 across their tested transits. M3's earlier digit-2
receiver-combination result remains archived. Its fresh groups pass
some restricted same-layer and generator tests, and miss the full
receiver-combination criterion. Conditional MLP relay evidence passes
in M1, M3, M4 and M10 across tested contexts. The archived four-hop
MLP relay evidence in M2 and M5 comes from the longer pathway assay.
M1's new local relay extends its earlier receiver-only four-hop
result in the local contexts.

M5 and M6 yield finite operator dependencies but their fresh candidates
meet none of the full role definitions in this table. At digit 5, M5
misses source scale and specificity, and its broad combination misses
blocking or replay. M6 misses source scale and specificity and the
combination loses to matched directions in the kill comparison. Their
longer archived pathways remain supported in the contexts where they
passed. These failures delimit what the frozen comparison recovers.

## Connected conditional circuits in M4 and M10

M10's digit-2 circuit passes the entire predeclared connected-split
criterion on the same 48 matched tuples. Fifteen of the sixteen
factorial edit conditions produce 48/48 exact overflow digits. The
joint edit for sum eight with zero incoming carry is exact on 47/48.
The selected transit group suppresses the incoming-carry contrast by
35.76 [35.61, 35.88] logits at sum eight and 35.10 [34.35, 35.71]
at sum ten relative to nine. The zero-carry generate edit gives 48/48
exact digits and a 35.72 [34.14, 37.03] logit increment. Blocking its
receiver removes 21.51 [20.83, 22.17] logits. Restoring the query after
native source and transit lesions recovers 30.43 [29.93, 30.92] logits
of conditional contrast in the kill comparison.

| Stage | M4 at digit 5, published reference | M10 at digit 2, fresh confirmation |
|---|---|---|
| Incoming carry | E1 token 10. L2 values including 844, 731 and 680, with earlier writes in the full source group. | E1 token 10. L2 MLP and L3 K/V operators. Finite L2 up c1002 → L3 O c702 at the query. |
| Propagate | E5 token 6. L2 keys c942, c680, c731, c348 and c141. | E2 token 9. L1 MLP-down, L2 K/V and L3 values. Finite L2 V c244 → L3 O c139. |
| Independent generate | E5. Separate earlier writes and L2 values. The published generate test uses the extended **query receiver** for this role. | E2. Seventeen non-key members of the 18-member propagation coalition. Finite L3 V c680 → L3 O c139. The selected comparison has no L3 E2 key-control group. |
| Combination into receiver | Same-layer L2 E1 values and E5 keys interact in native attention. The conditional query receiver contains O c702, c755, c139, c693, c370 and c918. | Blocking and replay establish conditional combination into L3 O c139, c702 and c693 at token 12. A restricted same-layer K/V combination does not pass, leaving earlier and distributed combination open. |
| Downstream relay | L2 query up c475, c713 and c837, and gate c846, c837 and c475. | L3 query up c846, c713 and c475, and gate c846, c666 and c475. Finite O c139 → up c846. |

For M10 the last finite edge changes the target coefficient by about
7.75 in the one-carry, sum-nine state. At that receiver the one-carry
kill interaction is blocked by 30.10 [30.03, 30.18] logits and
replayed at 30.33 [29.97, 30.69]. The selected MLP group mediates
15.99 [15.82, 16.15] logits of the receiver replay. These effects tie
the exact output computation to the query and relay. M4 provides a
closely matched local input–output function at a different transit
position and a different physical layer. No new M4 run was performed.


```mermaid
flowchart LR
  subgraph M4["M4 · transit digit 5"]
    A4["E1 token 10 · L2 carry values"] --> H4["L2 attention · conditional combination"]
    P4["E5 token 6 · L2 K942, K680, K731, K348, K141"] --> H4
    H4 --> R4["Query token 12 · L2 O702, O755, O139, O693, O370, O918"]
    G4["E5 independent generator · L1 writes and L2 values"] --> RG4["Extended L2 query receiver · O117, O119, O510 and peers"]
    R4 --> L4["Query L2 MLP relay"]
    RG4 --> L4
    L4 --> Y4["Overflow digit"]
  end
  subgraph M10["M10 · transit digit 2"]
    A10["E1 token 10 · L2 MLP and L3 K/V"] --> R10["Query token 12 · L3 O139, O702, O693"]
    P10["E2 token 9 · L1 down, L2 K/V, L3 values"] --> R10
    G10["E2 independent generator · 17 non-key members"] --> R10
    P10 -.-> U10["Earliest nonlinear combination unresolved"]
    R10 --> L10["Query L3 MLP relay · up846, up713, up475 and gate846, gate666, gate475"]
    L10 --> Y10["Overflow digit"]
  end
```

Solid arrows represent group-level causal evidence in the reported
contexts. The finite edge table identifies the individual measured
parameter links and the arithmetic state of each probe.

## Shared dictionary IDs and open dependencies

The incoming-carry coalitions of M1, M2, M3, M4 and M10 all contain V
c680 at some supported position. Independent-generation coalitions in
M2, M3, M4 and M10 all contain MLP-down c212 and values c141 and c1021
among their validated groups. The receiver-to-MLP coalitions in M1,
M3, M4 and M10 include up c475, up c713 and gate c846. The trained
rank-one factors remain model specific. These recurrences describe
coalitions with equivalent measured roles.

The sixteen targeted individual receiver tests across the fresh
models used c139, c693 and c702 wherever present in the chosen context.
None meets the full two-direction, two-off-state singleton criterion.
Several individual finite dependencies survive, including those in
M10 above and M3's E2 L1 MLP-down c212 → L2 O c139. This supports
specific directed dependencies in measured states while leaving
universal single-component correspondence unresolved.

The strongest cross-model circuit recovered here is **local conditional
carry in M4 and M10**. M10 also passes the complete new connected-split
criterion at digit 2. Global precedence in M4 remains at 2,297/2,592
exact outputs across 162 states. The frozen decisive-E5 extension did
not qualify for full-grid confirmation. No cohort-wide global arithmetic
circuit or single feature attribution is established by these results.
[Final M4 boundary experiment](../toy_m4_decisive_v1/REPORT.md)

[Comparative component diagrams](results/circuits.pdf) · [Model and digit roles](results/roles.csv) · [Exact physical operators](results/operators.csv) · [Finite edges](results/edges.csv) · [Raw receipts](results/raw) · [Reproduction instructions](REPRODUCE.md)
