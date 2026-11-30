# B2 · Why does Gemma Down/MID:27 prefer selected months?

## Question and new design

B independently confirmed a large local Up/MID:27 → L14 Down/MID:27 effect in written and ISO dates. Within-active month-identity donors lost to their matched controls. Written month labels and same-surface product codes often retain support. ISO activation and native ungated reading can vary with context at identical token positions. These observations leave competing lexical, ordinal, numeric-token, context-dependent, distributed and sparse-selection explanations. [Prior Experiment B](https://github.com/ntvinh2005/multimodel-ASPD/blob/304870a5ad5563f0d77143ece3a9ee2f5cafb96e/docs/multimodel/results/aspd_v31_experiment_b_month_mechanism.md)

The discovery cohort contains ten independent families, all 12 months, and nine forms. It crosses day-first dates, matched same-surface code headers, month-first dates, bare written labels, ISO dates, ISO same-surface codes, numeric day versus month, bare numeric labels, and a non-calendar list with the printed month name assigned either first or third rank. Dates, codes and numeric controls include 01/11 and 02/12. This test includes January and December and measures chronological month rank separately from assigned list position. All native spans and the date/code token-position matches are checked across three tokenizers.

## Measurement and qualification

Every earlier frozen model contributes to the original natural joint BatchTopK encode. Gemma's native matrices supply the component-level profiles. Full task text retains all aligned anchors. Each family has two rotated six-month blocks, which keep all exact contrasts for a specific month in the same natural pool and prevent a fixed block assignment for any month across families. Statistical uncertainty still counts the family once. All natural pools contain 2048 anchors with the pinned K=32 and separate PRE/MID banks. The run records selected binary support, continuous selected score, native ungated matrix-input projection, gated coefficient and normalized write, including independent solo/batch disagreement.

The Gemma profile records every dictionary slot at L14 Down and scans up to twelve archived date-active representatives per other physical matrix with coverage. The comparative analysis fits chronological rank and the best one-step threshold on training families and predicts a distinct family. A categorical month-identity fit and an intercept-only fit provide baselines. A better predictive fit compares descriptions of these exemplars. A causal ordinal claim would still require an assigned-order change matched for lexical tokens. Word/number and contextual controls compare native reading before selection.

Candidate nomination requires beta above the prior .07 threshold, active representation in at least 60% of cases per format for an uncovered month, and a contrasting month at no more than 40% across formats. The output reports learned coverage and same-surface control selectivity. The two highest nominations and the established Down/27 receive predeclared preferred and nonpreferred source-corridor tests. Matching uses an active same-matrix learned write at comparable natural strength and a seeded equal-norm write. Native L22 H1 receiver routing stays clean. Where the candidate and the established component jointly fire, the local write sum is removed and each write is restored separately. The interpretation of an interaction is non-additive dependence within that boundary, with compensation requiring further direct evidence. No held-out examples are used.

## Reproduction

```bash
python -m aspd.multimodel.cli.profile_temporal_b2 prepare \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --output "$PREPARED"
python -m aspd.multimodel.cli.profile_temporal_b2 run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$PREPARED" --background "$BACKGROUND" --output "$OUTPUT" --causal
```
