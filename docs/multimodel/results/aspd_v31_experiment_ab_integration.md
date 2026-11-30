# AB · Does the earlier month branch feed the later date-structure branch?

## Recovered evidence

The Gemma L14 Gate/MID:7417 physical instance has an exact receiver-local effect on L14 Down/MID:27 in B and a retained Taylor relationship with L15 Down/MID:7417 in A. The A and B archives have different exact source anchors. The shared physical identifier alone establishes neither a common function nor mediation. Gemma L15 Gate/MID:1117 → L15 Down/MID:7417 → L16 V/PRE:1529 qualified in the earlier A study. Earlier B established L14 Up/MID:27 → L14 Down/MID:27, a total source-corridor effect on L22 H1, and partial L19 native MLP mediation of the late message. Its query MLP result did not beat every restoration control.

The archived B corridor cases also measured the A coefficient while leaving intervening native computation live. Down/27 removal changed L15 Down/7417 by +0.038563 raw coefficient over 8 discovery families and +0.035210 over 24 independent local-confirmation families. The latter covers 48 written cases with natural joint support and 24 positive family means. That receiver was exploratory. Its strength relative to matched active controls and its role in the late retrieval response remain open. Neither B nor A establishes L16 V/1529 as a parent of the later retrieval operation. [Integrated prior report](https://github.com/ntvinh2005/multimodel-ASPD/blob/b311bafcf1eb92976c53099f3381e4496bbd3134/docs/multimodel/results/aspd_v31_parallel_mechanistic_discovery.md)

## Unified cohort and intervention boundary

Ten fresh discovery families cross two late months and an early sentinel with dates and identical-surface code labels. The primary written date has matched neighboring day, year and paraphrase contrasts. ISO late and earlier cases report population coverage separately. Canonical month-end anchors are verified over all three native tokenizers. Critical same-surface and numeric controls preserve the native month IDs and positions. All prompt and background anchors are subject to the unchanged 2048-anchor joint natural BatchTopK calculation, with 32 selected coordinates per anchor on average and separate PRE and MID banks. Interventions preserve clean natural binary support. Gemma supplies the native causal readout.

The intervention modifies the selected rank-one write on the original month-end native token. Each block can recompute normally at the month span. An end-of-block clamp restores off-span positions from the equal-shaped clean row. L15 Down/7417 restoration subtracts the change in the active component's coefficient times its write vector, leaving the rest of the native MLP projection live. L19 MLP restoration instead replaces the full native operator write at the month-end token. Their joint restoration tests overlap and is not interpreted additively. L22 V restoration reuses clean native values at the source span. The query replay edits only L22 H1's source contribution with clean recipient routing and checks all other receiver inputs. The clamp can exclude a route that would otherwise go through tokens outside the month span before returning to the source. Any effect across complete native layers is a corridor total effect or a selective-restoration result under that boundary.

Discovery compares raw and normalized signed B→A response with B's previously active L14 Down/MID:1117 peer and a seeded equal-norm random write. Restorations compare the same operation under each source edit, keeping the source change. A component-only restoration tests a hypothesis distinct from the full L19 native MLP restore. Primary sensitivity checks use the historical B criterion of ten times the measured independent clean backend floor and preserve the 90% resolution rule as a reportable qualify check. Independent-family 95% percentile intervals average cases within each family and retain exact numerical floors, partner coverage and all population cases. A positive discovery result can nominate an independent test. It does not authorize a broader claim about role or generic temporal computation.

## Reproduction

Use the frozen B v2 config to resolve the v3.1 step 61,036 runtime contract. AB has a separate cohort, source revision, job name and output directory.

```bash
python -m aspd.multimodel.cli.trace_temporal_ab prepare \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --output "$PREPARED" --families 10
python -m aspd.multimodel.cli.trace_temporal_ab run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$PREPARED" --background "$BACKGROUND" --output "$OUTPUT"
python -m aspd.multimodel.cli.trace_temporal_ab summarize \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$OUTPUT" --output "$SUMMARY"
```

## Discovery observation and confirmation decision

Job 53451928 measured 120 cases from 10 families on one B200 and four CPUs. The first two-family canary took 5.16 seconds. All native cases took 23.82 seconds, and the runner took 253.74 seconds including the checkpoint load and joint encoding. Slurm allocation elapsed 4m34s. Peak PyTorch reserved memory was 65.33 GB (60.85 GiB). No-op replay and clean L22 V recovery were exact in every case.

All 20 late written dates were A/B/V coactive and had an active same-matrix control. The signed normalized B→A coefficient shift was +0.02580 [0.02131, 0.03000]. It exceeded the random write by +0.00849 [0.00063, 0.01545], while the learned magnitude exceeded the B target shift by +0.02329 [0.01385, 0.03383]. Thus B removal causes a bounded total A response, but the coefficient magnitude itself did not demonstrate feature-specific coupling.

| Selective A restoration during B removal | Signed attenuation [family 95% CI] | Advantage over active learned restoration | Advantage over random restoration |
|---|---:|---:|---:|
| L22 H1 month-foil oriented source message | +0.001694 [0.001273, 0.002058] | +0.004870 [0.003665, 0.006121] | +0.002089 [0.001287, 0.002901] |
| L22 query MLP | +0.000179 [0.000092, 0.000273] | +0.000523 [0.000303, 0.000749] | +0.000225 [0.000064, 0.000408] |

The native L19 and joint restores did not independently beat the random comparator for the receiving MLP. Written code rows also showed selective A attenuation, so the discovery data alone do not establish that the route is calendar-specific. This nominated only the matched-control A-selective restoration in the original late-date boundary.

The frozen independent test uses 24 fresh families, separate new prefixes and query templates, different date values and distinct joint natural backdrops within the sealed cache. Confirmation requires at least 12 eligible paired families, positive pointwise 95% lower bounds for signed attenuation and its advantages over both controls at both receivers, and the established 10× backend floor with at least 90% numerical resolution. Other premeasured arms remain comparators. A successful test would support a contribution mediated through the rank-one L15 A write within the tested corridor. It would leave exact intermediate nodes, a direct cross-layer edge, and any specific L16 V bridge open.

```bash
python -m aspd.multimodel.cli.trace_temporal_ab freeze \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$DISCOVERY" --summary "$DISCOVERY_SUMMARY" --output "$FREEZE"
python -m aspd.multimodel.cli.trace_temporal_ab prepare \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --split heldout --families 24 --output "$CONFIRMATION_PREPARED"
python -m aspd.multimodel.cli.trace_temporal_ab run \
  --config configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml \
  --prepared "$CONFIRMATION_PREPARED" --background "$BACKGROUND" \
  --freeze "$FREEZE" --output "$CONFIRMATION_OUTPUT"
```
