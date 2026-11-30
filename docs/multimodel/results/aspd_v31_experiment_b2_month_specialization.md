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

## Why Down/MID:27 prefers some months

Gemma's physical L14 `mlp_down` / MID 27 reads a selective pattern of written month names and context-dependent numeric cues. A simple chronological threshold fits poorly even before BatchTopK. In written day-first dates the categorical profile predicts new templates with mean squared error .00180, versus .02111 for the best single chronological step and .03785 for linear rank. In ISO the corresponding errors are .00341, .02569 and .05511. The step cutoff is fitted on training families only. Categorical prediction summarizes the sampled lexical identities, and leaves the underlying numerical computation open.

| Form | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Day-first written dates | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 10 | 10 | 10 | 10 | 10 |
| Same-surface written codes | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 6 | 10 | 10 | 10 | 10 |
| Month-first written dates | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 10 | 10 | 10 | 10 |
| Bare written labels | 0 | 10 | 0 | 10 | 0 | 0 | 10 | 10 | 10 | 10 | 10 | 10 |
| Noncalendar ordered label | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 10 | 10 | 10 |
| ISO dates | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 10 | 10 | 10 |
| ISO codes, same digits at same native positions | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

![Natural shared-gate support on the measured ten discovery family pools](aspd_v31_experiment_b2_month_specialization_assets/discovery/natural_support.png)

Each cell is natural gate support over ten families. Bare numeric identifiers and matching digits in day position also yield 0/120 each. Numeric spans contain two native Gemma tokens and the Down projection is measured at the second one. Written month spans contain one. Both formats were matched between date and code for their complete selected token spans and native positions across Gemma, SmolLM2 and Granite. The native cohort preserves the range of positions, token IDs, score and aligned anchor for each record. In a representative paired ISO contrast, changing only `date` to `code` for November changes the native ungated calendar-minus-code projection by −0.88117 [−0.94143, −0.81893]. The equivalent written contrast is −0.17757 [−0.21069, −0.14567]. Across ISO dates the ungated projection is −0.911 for November versus −0.514 for December and +0.106 for April. History and new data agree that the binary boundary sharpens a native selectivity already visible without the gate. The tests leave a simple chronological rank mechanism unsupported. They support lexical sensitivity in written contexts and role-sensitive native reading in the tested numeric contexts.

### Causal discovery

The largest two complementary nominations are Gemma L14 `mlp_down` / MID 50 and 1383. Natural support for 50 covers January and February in both written and ISO dates, 10/10 each. Its January date-code difference is weak because 50 also fires on written January codes, ISO January codes and digits `01` in day position in all discovery families. March remains conditionally supported, with 4/10 written, 10/10 ISO, and 9/10 written codes. MID 1383 supports February through May in written dates and their same-surface codes, all 10/10. In ISO dates it is concentrated on April, 7/10, with no ISO code or day-position support. These overlaps contradict calendar-only or strictly disjoint month partitions. The 2488 and 1401 nominations remain descriptive.

| Source write removal | Independent families | L22 H1 signed month-axis fraction [95% CI] | L22 receiver MLP signed month-axis fraction [95% CI] |
|---|---:|---:|---:|
| L14 Down MID 50 · written January/February | 10 | +0.09359 [0.06467, 0.12235] | +0.01228 [0.01079, 0.01391] |
| L14 Down MID 50 · ISO January/February | 10 | +0.16428 [0.06806, 0.26209] | +0.00909 [0.00561, 0.01265] |
| L14 Down MID 1383 · written April | 10 | +0.18951 [0.17970, 0.19962] | +0.00488 [0.00441, 0.00551] |
| L14 Down MID 1383 · ISO April | 7 | +0.28863 [0.26524, 0.30795] | +0.00670 [0.00607, 0.00724] |

All four preferred-population comparisons exceeded both equal-norm controls at both sites with positive family-level 95% lower bounds. Learned gaps at the message/MLP were +.10652/+.01514 for 50 written, +.19321/+.01100 for 50 ISO, +.22116/+.00711 for 1383 written and +.24348/+.00723 for 1383 ISO. Down/27 does not pass the same controlled late-effect rule in these selected examples. The three lineages differ from the exact local earlier Down/27 result. The B2 source intervention subtracts a rank-one term from the native matrix output and tests a total effect through a multi-layer corridor with fixed late query routing. It preserves the native source remainder and natural selected support. It never re-encodes support after removal. This design can tie a source write to an internal readout without locating an isolated edge across the intermediate layers.

There are zero to three active discovery cases per format in the nonpreferred arms and only two coactive cases with both 27 and a nominated complement where partner restoration was possible. Those arms support neither a causal preferred/nonpreferred interaction test nor compensation. Nonpreferred population support and conditional causal results are published separately. Old within-active MID 27 donor controls remain failed. Signed removal effects are directional changes toward the corresponding clean next-month donor axis, rather than a demonstration that the component carries that month identity.

```mermaid
flowchart LR
  E50["Gemma L14 Down MID 50 · final month token"] -->|"bounded native corridor · written +.0936, ISO +.1643 · 10/10 families each"| H["Gemma L22 H1 fixed-routing source-to-query message"]
  E1383["Gemma L14 Down MID 1383 · final month token"] -->|"bounded native corridor · written +.1895, ISO +.2886 · 10/10 and 7/10 families"| H
  H -->|"native receiver replay · signed query MLP shifts above"| R["Gemma L22 native query MLP"]
```

For example, `Annotated form shows the date: 2475-01-17` is a measured ISO January source for MID 50, with Gemma final source token 14, query token 26 and aligned month anchor `9cfcc2e213b8b3771c8ec4afe47e53581040cb48a16fa45a9103f634a30312d9`. The April source `2475-04-17` is recorded for MID 1383 at the same native positions, anchor `4d400caee5f756dabe3ac0a2602560dff6f62dd33fbf1cfc5cfb7c8385a5fb14`. Each native head and MLP uses its measured coordinates rather than an ASPD gate identity.

The first joint encode and checkpoint load dominate run time. Job `53452661` ran 4m44s at 1 B200 and 4 CPUs, with 261.71 s measured by the runner and 68.05 GB reserved peak GPU memory. The opening causal canary extrapolated 18.3 s. All 117 planned case bundles completed in 13.02 s. The maximum independent clean replay message floor over the 117 cases was 3.74 × 10⁻⁵. The native Down matrix's maximum solo vs batch projection discrepancy in its first 24-row batch was 2.09 × 10⁻⁶, or 1.96 × 10⁻⁵ over all 56 measured matrices. Exact no-op replay is required. All 8,192 slots were included at L14 Down and 8,828 physical matrix-slot combinations were profiled in total. These matrices were read from Gemma. The other two frozen models participate in the joint encoding.

### Frozen independent design

The independent stage preselected 24 distinct families with six new wording templates, different years and days, eight selected months, exact written/ISO code controls and numeric day controls. The prespecified tests nominate MID 50 for 12 January and 12 February families, and MID 1383 for April in all 24. Inactive cases stay in the population. For active causal qualification the contrasts require a frozen naturally active learned peer at both readouts alongside the norm-matched perturbation. Peers are fixed at `(7417)` for written 50, `(4259)` or `(7983, 1657)` for ISO 50 in January or February, `(7417, 1117)` for written 1383 and `(1657)` for ISO 1383. The primary rule requires at least 12 independent matched families in each feature/form cell, six signed pointwise 95% lower bounds above zero, and at least 90% of paired families above ten times each measured clean numerical floor. The clean late-V restoration is an exact cancellation check at the fixed-routing receiver boundary. It leaves intermediary mediation unspecified. Results are calculated without changing any of these rules after observing the held-out cases.

### Interpretation against the competing hypotheses

| Hypothesis | Result |
|---|---|
| H1 Ordinal threshold or late-year | The generated contexts reproduce a late-subset preference. Early written exceptions, format-dependent August support and poorer out-of-family chronological fits argue against a single monotone threshold. No causal ordinal remapping was tested here. |
| H2 Particular written names | Supported in the sampled text. Bare labels and code roles continue to elicit the write. The bare condition repeats the same source prefix across families and measures its robustness to the natural pools, so generalization over wording there is untested. |
| H3 Numeric token pattern | Identical numeric ISO spans give different native reads under a date versus code prefix. Identical month digits at the day position fail MID 27 support. Numeric token identity alone is insufficient. |
| H4 Calendar-dependent specialization | Supported for sampled ISO cues, with matched native token positions. Written support on codes and noncalendar labels prevents a format-independent calendar claim. |
| H5 Generally lexical feature | A plausible account of much of written support. ISO role sensitivity before TopK requires context-sensitive reading in those paired prompts. Full lexical/paraphrase generalization remains open. |
| H6 Complementary groups | There are complementary natural coverage and bounded source-corridor responses for two physical Down writes. Overlapping written roles, heterogeneous ISO support and sparse coactivation constrain claims about organization, compensation and month identity. |
| H7 BatchTopK creates the preference | Choice of pool influences support, but sizeable matched cue effects and systematic non-monotonicity already occur in the ungated coefficient. Pre-TopK encoder logits are outside these records. |

All continuous gate scores in the archive are the selected outputs of the actual joint BatchTopK gate. Their value is zero at unselected coordinates. The native read, coefficient and normalized write are separately recorded. The same-matrix learned perturbation retains the natural direction of an active peer and rescales it to the target's norm. Across preferred discovery cases the applied norm mismatch is at most 1.2 × 10⁻⁷. Before rescaling, peer-to-target norm ratios have medians .765 and .571 for 50 written and ISO, and .918 and .939 for 1383. These controls establish equal intervention strength within the boundary. Learned peers remain imperfect matches for original activation magnitude across formats.

## Independent causal results

The frozen test qualifies three of four format-specific cells. Removing MID 50 changes the late message and query MLP in both forms; removing MID 1383 changes both readouts in written April cases. The results establish complementary contributions in Gemma under the tested boundary. They leave the semantic contents of the physical rank-one writes and their connections through the intervening layers open.

| Target and format | Naturally active and matched families | Signed head message [95% CI] | Signed query MLP [95% CI] | Frozen result |
|---|---:|---:|---:|---|
| Down MID 50, written January/February | 24/24 | +0.09699 [0.07916, 0.11523] | +0.01155 [0.01036, 0.01279] | Pass |
| Down MID 50, ISO January/February | 24/24 | +0.14346 [0.08692, 0.20039] | +0.00885 [0.00670, 0.01109] | Pass |
| Down MID 1383, written April | 24/24 | +0.18416 [0.17373, 0.19470] | +0.00555 [0.00508, 0.00611] | Pass |
| Down MID 1383, ISO April | 9/24 | +0.27630 [0.26252, 0.29167] | +0.00704 [0.00637, 0.00779] | Fails 12-family support minimum |

Paired advantages over the active learned and norm controls, respectively, were +.10472 and +.08449 at the head and +.01387 and +.01107 at the MLP for written 50. For ISO 50 they were +.18081 and +.12777 at the head, and +.01074 and +.00820 at the MLP. For written 1383 they were +.20878 and +.15956 at the head, and +.00780 and +.00522 at the MLP. All corresponding 95% confidence bounds were positive. The conditional ISO 1383 contrasts remain positive in its nine paired families. The frozen coverage gate keeps that cell unqualified. [Confirmatory effects and paired confidence intervals](aspd_v31_experiment_b2_month_specialization_assets/confirmation/causal_summary.json)

All six confirmatory contrasts exceeded 10× their independently measured clean floors in every matched family. The maximum clean discrepancy across 192 completed intervention bundles was 4.06 × 10⁻⁵ in the head message and 1.52 × 10⁻⁵ in the query MLP. Equal-norm perturbations matched the target to within 1.2 × 10⁻⁷. Native learned peer norms before rescaling had medians .762 for written 50, .669 for ISO 50, .946 for written 1383, and .864 for the conditional ISO 1383 rows. Returning the relevant source-span native L22 V to its clean value exactly canceled the measured H1 and query MLP perturbations in 192/192 cases. This tests the readout boundary without identifying intermediary mediation. Primary written native source positions were 10–11 with query 24–25. ISO used final numeric month position 14–15 with query 26–27. Exact coordinates and anchor IDs are in the raw records.

Activation controls constrain the interpretation. In the independent families, September–November MID 27 support reached 24/24 in written dates, written codes and ISO dates, and 0/24 for the matched ISO codes. The ungated November date-minus-code difference repeated at −0.22185 [−0.25642, −0.19287] written and −0.71768 [−0.76536, −0.67051] ISO. MID 50 replicated written January and February support for both date and code forms, each 24/24. ISO January codes and the same numeric day maintained support in 16/24 and 24/24. ISO February codes were 5/24 and February as a numerical day 0/24. MID 1383 supported written April date and code 24/24. Its ISO April code and day controls were 0/24. The observed native context effects generalize to this cohort. The written coactivations and numeric day exceptions limit a calendar-only interpretation. Outside preferred cells, frozen nonpreferred arms were naturally active in 7/24 written and 8/24 ISO for 50, and 7/24 written and 0/24 ISO for 1383. Only one primary held-out arm was coactive with 27. These data do not support inference about causal preference on nonpreferred inputs or between-component compensation.

| Stage | Source commit | Cohort and intervention cases | Slurm | Runner and GPU reserved peak | Measurement seal |
|---|---|---|---|---|---|
| Discovery | `05db27931bca325344ba2a960939bd378c18494a` | 10 families, 1080 profiles, 117 interventions | `53452661`, 1 B200, 4 CPUs, 4m44s | 261.71 s and 68.05 GB | `fbf7e9125f9fe09f427844d9225714136e2ddd97b0ab1a09504897a1272241cd` |
| Confirmation | `0f08d6667b982ca567b60e422a0d58f1c4ceb10c` | 24 families, 960 profiles, 192 interventions | `53454417`, 1 B200, 4 CPUs, 5m04s | 290.10 s and 65.67 GB | `25a75ea3c77d48743a2fc790aa87c2b51cc05784073874b580ecef849a2dc2a0` |

Confirmation measured all 192 causal cases in 24.80 seconds after first-stage joint encoding and native capture. Runner peak host RSS was 6,108,836 KiB. The frozen independent preparation seal is `6bd343325cdbc2ba0def8bda756d9f5f3c66968d0fea6babf1e5e28801070e40`; discovery uses `77fecd9152f1689c18268eccceb646dce3a7b4fd7d9f205a10a06bc4e6c548ec`. Primary task pools are disjoint across stages, 512–531 for discovery and 532–555 for confirmation. These are model-local Gemma causal results. SmolLM2 and Granite preserve the frozen shared encoding context, without separate B2 causal intervention results.

## Reproduce the independent stage and inspect numeric artifacts

```bash
python -m aspd.multimodel.cli.profile_temporal_b2 prepare \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --split heldout --families 24 --output "$B2_CONFIRM_PREPARED"
python -m aspd.multimodel.cli.profile_temporal_b2 run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --split heldout --prepared "$B2_CONFIRM_PREPARED" --background "$BACKGROUND" \
  --output "$B2_CONFIRM_OUTPUT" --causal
```

Use the checkpoint manifest `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`, the full v3.1 validation-background manifest `b83d21e7cbdc2fd666bfbf61e469152e3ab72a871e61224172734492e3e96fa1`, and `slurm/multimodel/aspd_v31_temporal_b2.sbatch` for the pinned Slurm wrapper. The measurement and preparation manifests specify individual model and tokenizer revisions, config, seeds, cache split, exact sequence statistics, and source revision. `native_projections.npz` gives raw signed matrix-input reads for the ordered `profiles.jsonl` rows, with columns from `selected_matrix_features` in `summary.json`. `down_support.npz` contains boolean `gate`, continuous selected `score`, and signed contribution divided by the established matrix scale `signed`, over the same rows and global Down indices. The prepared cohort supplies prompt text and full native tokenization for all models. The causal JSON records the frozen physical component IDs, model-native source/query positions, aligned anchor, signed fractions, vector norms, arm-specific source writes, learned peer identities, and floor diagnostics.

In the asset directory, run `sha256sum -c SHA256SUMS`. Compressed JSONL files use `gzip -n`; `gzip -dc` restores the exact original bytes for comparison with the preparation and measurement manifests. The support heatmap can be rebuilt with `python render_natural_support.py discovery/summary.json discovery/natural_support.png`. Test validation passed `python -m pytest -q tests/test_temporal_b2_specialization.py` with 5 tests, plus Ruff checks and `bash -n` on the Slurm script.

[Discovery outputs](aspd_v31_experiment_b2_month_specialization_assets/discovery/) · [Independent outputs](aspd_v31_experiment_b2_month_specialization_assets/confirmation/) · [Checksums](aspd_v31_experiment_b2_month_specialization_assets/SHA256SUMS)
