# Experiment C2 · Ordered symbolic sequences

C2 asks whether the circuit containing MID:4089 carries assigned order and distance, or responds selectively to familiar range structure. The main discriminating observation changes the assigned ranks while preserving the final pair of names, their positions, and the direction marker.

## Archived evidence and hypotheses

The previous Experiment C measured the following second-position interactions. All listed projections use separate physical rows of the named MID bank. Near-parallel Gate and Up read directions are consistent with a common local input. Distinct writes enter the native gated product. Earlier transport is still unresolved. The two branches carry different native writes, and current evidence does not identify independent semantic channels.

| Model | Native layer | Archived local components | Prior limits |
|---|---:|---|---|
| Gemma 2 | 16 | Gate, Up, Down, and O/MID:4089 | Two independent qualified primary contrasts concern stock frames and changes of the preceding year. |
| SmolLM2 | 8 | Gate, Up, Down, and O/MID:4089 | Exact O branch and local coupling were measured. Preceding-value donor effects lacked specificity. |
| Granite 3.3 | 18 | Gate, Up, and Down/MID:4089 | Native L22 attention follows the L18 MLP and cannot supply its input. |

The archived price marker comparison replaced “to” with “through” while holding the numbers and receiver coordinates fixed. It produced secondary donor-directed responses in three models. The contrast confounds lexical and end-inclusion differences. The separate T1 source-only archive measured support on 3/20 implicit intervals, 20/20 explicit intervals, and 10/10 explicit integer probes. The T1 prompts differ from C2. [Experiment C](https://github.com/ntvinh2005/multimodel-ASPD/blob/a54d13c79582886abda701f18241b19bfe69eef9/docs/multimodel/results/aspd_v31_experiment_c_relational_composition.md) · [T1 report](https://github.com/ntvinh2005/multimodel-ASPD/blob/3d107d2bbbfb82bce772f10a347334cb1b1d48b9/docs/multimodel/results/deep_temporal_t1.md).

C2 contrasts second-position, frame, lexical-category, natural-order, signed-distance, and assigned-order explanations. A signal at the second position can be evaluated for its relation to both values and their assigned ranks. Assignment-sensitive ungated reads can occur with absent binary support. Such reads do not imply a nonzero selected rank-one write.

## Discovery design

Ten independent families yield 940 prompts. Each family contains 80 natural-range records and 14 explicit-rank records. The natural panel covers years, linear weekdays, linear months, chapters, letters, grades, indexed codes, cities, people, and colors. Every domain has forward-template, reverse-template, equal-value, smaller-distance, identity-shift at constant distance, unordered pair, singleton, and alternative-marker cells. Weekdays and months are explicitly linear within a single week or year. The semantic ranks of cities, people and colors are left undefined in the natural panel.

The assigned panel crosses two possibilities for each named endpoint with two explicit rank maps. Rank reflection flips the sign and preserves the absolute distance. Both maps use the same numbers and names, with the same order of listed names. The direction-matched controls reorder the operational mappings without changing them, change an irrelevant list, translate all ranks, paraphrase the rank instructions, or change the range marker. A nearer-rank contrast changes magnitude and keeps direction and endpoint names. Assigned direction pairs keep the native second-anchor coordinate and complete second-entity token sequence in 40/40 comparisons per model. Other pairs retain their individual token audits.

Native behavior is measured at the last aligned token on the very prompts used for profiling. The four balanced choices cross two signs and two magnitudes. The correct answer and the foil order are counterbalanced. Scores retain the one-token candidate identities and native final anchor. Direction and exact signed distance are scored separately with 1/2 and 1/4 chance rates. Earlier endpoint reads use their own aligned anchors and cannot attend to the later answer options.

## Numerical and intervention boundaries

All natural support comes from the unchanged joint three-model BatchTopK encoder in 2,048-anchor pools. Every model is read at its own aligned position. The run verifies 65,536 binary support entries per bank and exact correspondence to positive continuous support. C2 packs each assigned group in one pool and preserves the complete matched set of each natural domain. Natural backgrounds reuse 512–532 from the sealed cache. The older endpoint-binding confirmation data and its reserved pool coordinates 536–559 remain untouched.

At the native second position, C2 caches the Gate, Up, and Down projection boundaries. A coefficient donor replaces only a selected rank-one Gate or Up contribution when both sites have natural support. Removing the coefficient or restoring it recomputes the model's native activation and multiplicative product. The Down read is measured with clean binary support, clean external totals, and unaltered reconstruction remainder. The exact receiver-local arm record includes zero-edit parity, eager-versus-batched disagreement, coefficient sign and normalized magnitude, and realized displacement after the cast. The norms and active learned comparisons use the established C matching procedure. The pool does not implement an earlier cross-token message edit. The analysis therefore limits a successful donor result to the information present in the edited local writes.

```mermaid
flowchart LR
    R["Explicit rank instructions"]
    P["Second entity at audited native position"]
    R -. "Earlier transport remains a separate hypothesis" .-> P
    P --> G["Gate/MID:4089"]
    P --> U["Up/MID:4089"]
    G --> H["Native activation × Up"]
    U --> H
    H --> D["Down/MID:4089"]
```

At each model's same-layer Down matrix, the discovery scan also profiles the union of naturally active MID alternatives in each assigned family. A candidate must recur across six families and beat the listed-order, irrelevant-list, rank-translation, and paraphrase contrasts on coactive anchors to merit a targeted measurement. Selection relies on native signed changes oriented by the assigned sign. The scan is exploratory and scoped to the previously measured physical Down sites.

Measurements use the family as the unit of replication. A causal order claim requires native task competence, token- and position-matched natural coactivity, resolved movement toward the donor, and specificity against the controls. Candidate nomination uses the previous C reference thresholds of at least six supported families, 75% directional and resolved effects, and positive lower family-bootstrap bounds for both norm and active learned differences. Measurement and report retain all population coverage outcomes before applying eligibility. Independent confirmation is considered after a qualifying discovery result.

## Execution and reproducibility

The frozen checkpoint is step 61,036 at manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The pinned models and tokenizers are recorded in the prepared manifest. The local tests cover factorial contrasts, option balance, family aggregation, native MLP replay and archived decisions. The central lead admits one B200 and four CPUs per run. The first family benchmarks both natural and assigned panels. For the full run, a shorter paraphrase preserves exactly both endpoint positions and complete native token sequences in 10/10 families for each model. The full run can reuse the sealed natural pilot pool after verifying every prepared record and its order. The assigned pilot pool is remeasured because editing one example can change joint pool support.

```bash
python -m aspd.multimodel.cli.prepare_ordered_symbols \
  --config configs/multimodel/aspd_v3/experiment_c2_ordered_symbols_v1.yaml \
  --background "$SEALED_NATURAL_BACKGROUND" --output "$PREPARED"
python -m aspd.multimodel.cli.summarize_ordered_symbols \
  --run "$C2_DISCOVERY" --output "$SUMMARY"
python -m pytest -q tests/test_ordered_symbols.py tests/test_relational_composition.py
```
