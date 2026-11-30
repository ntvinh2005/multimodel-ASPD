# AB · Does the earlier month branch feed the later date-structure branch?

## Recovered evidence

The Gemma L14 Gate/MID:7417 physical instance has an exact receiver-local effect on L14 Down/MID:27 in B and a retained Taylor relationship with L15 Down/MID:7417 in A. The A and B archives have different exact source anchors. The shared physical identifier alone establishes neither a common function nor mediation. Gemma L15 Gate/MID:1117 → L15 Down/MID:7417 → L16 V/PRE:1529 qualified in the earlier A study. Earlier B established L14 Up/MID:27 → L14 Down/MID:27, a total source-corridor effect on L22 H1, and partial L19 native MLP mediation of the late message. Its query MLP result did not beat every restoration control.

The archived B corridor cases also measured the A coefficient while leaving intervening native computation live. Down/27 removal changed L15 Down/7417 by +0.038563 raw coefficient over 8 discovery families and +0.035210 over 24 independent local-confirmation families. The latter covers 48 written cases with natural joint support and 24 positive family means. That receiver was exploratory. Its strength relative to matched active controls and its role in the late retrieval response remain open. Neither B nor A establishes L16 V/1529 as a parent of the later retrieval operation. [Integrated prior report](https://github.com/ntvinh2005/multimodel-ASPD/blob/b311bafcf1eb92976c53099f3381e4496bbd3134/docs/multimodel/results/aspd_v31_parallel_mechanistic_discovery.md)

## Unified cohort and intervention boundary

Ten fresh discovery families cross two late months and an early sentinel with dates and identical-surface code labels. The primary written date has matched neighboring day, year and paraphrase contrasts. ISO late and earlier cases report population coverage separately. Canonical month-end anchors are verified over all three native tokenizers. Critical same-surface and numeric controls preserve the native month IDs and positions. All prompt and background anchors are subject to the unchanged 2048-anchor joint natural BatchTopK calculation, with 32 selected coordinates per anchor on average and separate PRE and MID banks. Interventions preserve clean natural binary support. Gemma supplies the native causal readout.

The intervention modifies the selected rank-one write on the original month-end native token. Each block can recompute normally at the month span. An end-of-block clamp restores off-span positions from the equal-shaped clean row. L15 Down/7417 restoration subtracts the change in the active component's coefficient times its write vector, leaving the rest of the native MLP projection live. L19 MLP restoration instead replaces the full native operator write at the month-end token. Their joint restoration can reveal overlap between routes. L22 V restoration reuses clean native values at the source span. The query replay edits only L22 H1's source contribution with clean recipient routing and checks all other receiver inputs. The clamp can exclude a route that would otherwise go through tokens outside the month span before returning to the source. Any effect across complete native layers is a corridor total effect or a selective-restoration result under that boundary.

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

## Independent confirmation

On 24 additional families, the only frozen primary test passed. Restoring the single active L15 Down/MID:7417 write during continued removal of L14 Down/MID:27 reduced the signed response at both the late retrieval head and its receiving MLP. The same restoration changed the response less when the source edit was a different active learned write or a norm-matched random direction. This establishes a partial model-local route through the A write within the measured source corridor. It leaves the function of the input signal open.

| Late readout | A restoration attenuation [95% CI] | Advantage over learned control [95% CI] | Advantage over random control [95% CI] |
|---|---:|---:|---:|
| L22 H1 source-to-query message | +0.001559 [0.001325, 0.001807] | +0.004364 [0.003718, 0.005003] | +0.001963 [0.001450, 0.002496] |
| L22 query MLP write | +0.000160 [0.000119, 0.000199] | +0.000463 [0.000350, 0.000577] | +0.000216 [0.000132, 0.000312] |

Each cell uses 24 independent family means and 2,000 bootstrap resamples. Effects are signed projection fractions, computed as the projection onto the corresponding natural month-foil displacement divided by its squared norm. The raw signed response after B removal averaged +0.02237 at the message and +0.003832 at the receiving MLP. The source-restore effect alone covers a small fraction of either clean month-foil axis. Its population is all 48 written late-date cases. All were naturally A/B/V coactive and supported the same learned peer, L14 Down/MID:1117. The norm differences from the target edit were at most 1.2 × 10⁻⁷ for that peer and 6.0 × 10⁻⁸ for the random direction.

The intervention-induced A coefficient increased in all 48 cases by +0.02353 normalized units on average [0.02122, 0.02593]. It exceeded the norm-matched random write by +0.00716 [0.00276, 0.01162], while the active learned write produced a larger coefficient shift by +0.02145 [0.01787, 0.02519]. The paired specificity result applies to the attenuation of the directional response under selective restoration. The B-to-A coefficient response remains compatible with general coupling.

### Source and receiver coordinates

Gemma source components in the diagram use native token 11 in all 48 primary cases. The recipient query is at token 25, 26 or 27. Both positions are zero-based, including the special-token convention in the saved tokenization. One measured prompt starts `The visitor book shows the date: 13 November 2330` and asks `What month is named here?`. The month token is ID 5516 at source 11 and the query is token 26. Its exact aligned month anchor is `508db0af726a3e8a8e6a22d1a71a6ca02345fcdf269dbcebf518dfa52fb031ef`. The cohort and raw record also contain native token IDs, span coordinates and query anchors for the remaining cases. [Confirmed cohort and raw records](aspd_v31_experiment_ab_integration_assets/confirmation/)

```mermaid
flowchart LR
  G["Gemma L14 Gate MID 7417 · 11"] -->|"receiver-local · +0.1460 · 48/48"| B["Gemma L14 Down MID 27 · 11"]
  U["Gemma L14 Up MID 27 · 11"] -->|"receiver-local · +0.3845 · 48/48"| B
  X["Gemma L15 Gate MID 1117 · 11"] -->|"receiver-local · −0.1635 · 48/48"| A["Gemma L15 Down MID 7417 · 11"]
  G -.->|"historical same-anchor Taylor · +0.00047 total here · CI spans 0"| A
  B -->|"bounded total · +0.02353 · 48/48"| A
  A -->|"native total · −0.1019 · 48/48"| V["Gemma L16 V PRE 1529 · 11"]
  A -->|"selective restoration · +0.001559 · 48/48 resolved"| H["Gemma L22 native H1 message · 11 → 25–27"]
  B -->|"bounded total · +0.02237 · 48/48 resolved"| H
  H -->|"fixed-routing replay · +0.000160 A mediation · 45/48 resolved"| M["Gemma L22 native query MLP · 25–27"]
```

Source-edge labels give signed destination coefficient changes in normalized units, with recurrence in the sign indicated. Head/query labels give signed month-axis fractions and numerical recurrence. The L14 Gate/MID:7417 → L15 Down/MID:7417 cross-layer nomination remains a historical same-anchor Taylor result. Its controlled removal here had a signed A response near zero, +0.00047 [−0.00548, +0.00618]. A total response at L16 V/PRE:1529 after A removal survives, but V removal changes the late head axis by only −0.000763 [−0.000965, −0.000569], compared with −0.06146 [−0.06419, −0.05887] after A removal. Neither contrast identifies a mediation route through V. The route may include residual carry and intermediate recomputation. No arm selectively blocks residual identity from another intermediate source-span operation.

Whole native L19 MLP and joint restorations remain secondary comparisons. Replacing the full operator can restore changes from multiple nested routes. The combined restoration cannot be decomposed into independent branches by addition. Restoring clean native L22 V exactly returned both chosen downstream readouts to the clean value for all 288 cases. This check concerns the declared fixed-routing boundary. It neither tests Q/K memory selection nor excludes routes that leave and reenter the month span.

### Population and alternatives

The frozen head and query restoration contrasts exceed ten times independent solo-versus-batch discrepancy in 48/48 and 45/48 written cases, respectively. Max independent floors were 1.25 × 10⁻⁶ in normalized A coefficient, 1.93 × 10⁻⁵ in message-vector norm and 1.91 × 10⁻⁵ in query-MLP norm. Same-run no-op and clean L22 V controls were exact. There were 48/48 coactive late written same-surface code cases, with exploratory selective A attenuation +0.000755 [0.000578, 0.000956] at the head and +0.000091 [0.000051, 0.000138] at the query MLP. Three of 24 early written dates and 3/24 early codes were A/B/V coactive. None of 72 ISO cases were jointly active. The B component alone had 24/24 natural support in the late ISO dates. These controls keep calendar-specific processing and cross-format generalization unresolved. A directional response along a measured month axis cannot establish the specific semantic content of the A write.

The most supported interpretation is that changing an earlier MLP contribution can alter a later written-date-sensitive write, and that restoring that later write selectively reduces part of the resulting retrieval perturbation. Other pathways remain independent possibilities. The evidence does not resolve how the earlier route encodes the written month or whether A incorporates the preceding number. It also does not establish this Gemma route in SmolLM2 or Granite.

## Measured artifacts and resource accounting

| Stage | Source revision | Families / cases | Slurm allocation | Runner / GPU peak reserved | Preparation seal / measurement seal |
|---|---|---:|---|---|---|
| Discovery | `91d6501c598d5377e0161d392b51b830af76a4b6` | 10 / 120 | `53451928`, one B200, 4 CPUs, 4m34s | 253.74 s / 65.33 GB | `fa5d1616b8a0a22cfb77fda5e3a39d6365a01d542b68a86b9928e0b272b1e554` / `28b95c93d3dd5c0468b639d13445b197c8d1a8b4a8b43fc5d8d182273277214e` |
| Confirmation | `7efdb1b8a0becb523a38d1a0fd31489c45f859d2` | 24 / 288 | `53452978`, one B200, 4 CPUs, 4m30s | 263.93 s / 65.93 GB | `b2b3c3dfae2aa9ea4afeeb5cc72c9d8dc52873737267b74bd722366aaa7f894b` / `b04a14273a4bfa5c768789cb4c35b738b9f99847b2614860393d8ea067d13843` |

The natural background seal is `b83d21e7cbdc2fd666bfbf61e469152e3ab72a871e61224172734492e3e96fa1`, using pool IDs 520–522 and 536–541 respectively. Preparation and measurement manifests pin the models, tokenizer revisions, checkpoint and normalization provenance. The source uses the frozen `temporal_experiment_b_v2.yaml` contract and `slurm/multimodel/aspd_v31_temporal_ab.sbatch`. The subgroup decisions and thresholds are frozen in the supplied plan. The sealed JSONL records are compressed with `gzip -n`; use `gzip -dc` to recover the bytes hashed by the original manifests. Run `sha256sum -c SHA256SUMS` from the asset directory to verify the release files. Offline validation ran `python -m pytest -q tests/test_temporal_ab_corridor.py` with 2 passing tests, plus Ruff and `bash -n`.

[Discovery records](aspd_v31_experiment_ab_integration_assets/discovery/) · [Frozen protocol](aspd_v31_experiment_ab_integration_assets/frozen-plan.json) · [Independent results](aspd_v31_experiment_ab_integration_assets/confirmation/) · [SHA-256 checksums](aspd_v31_experiment_ab_integration_assets/SHA256SUMS)
