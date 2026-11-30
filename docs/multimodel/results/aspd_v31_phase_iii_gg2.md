# Phase III-GG2 · Rank-one temporal circuit expansion

## Main result

On 24 fresh families, removing the naturally supported PRE:1529 value write at a selected month token caused controlled changes in physical MID receivers at the continuation in **both primary models**. The strongest verified paths are Gemma L16 V/PRE:1529 → L16 O/MID:5811 → L16 Down/MID:5811 and Granite L22 V/PRE:1529 → L22 O/MID:3821. Gemma also confirmed two other O receivers and a second downstream MLP edge. Granite's nominated Down receiver failed the active learned and restoration comparisons. The covered routing queries are only partially explained by their rank-one groups.

The prior [GG report](https://github.com/ntvinh2005/multimodel-ASPD/blob/7e3b361a6964e33e1fffd90e038df990671b9f8a/docs/multimodel/results/aspd_v31_phase_iii_gg.md) supplied native boundaries. The [integrated Phase II report](https://github.com/ntvinh2005/multimodel-ASPD/blob/a2ed7ff06e0641f18ef6b68ab34c8b5bbc126456/docs/multimodel/results/aspd_v31_next_stage_mechanistic_discovery.md) and [AB measurements](https://github.com/ntvinh2005/multimodel-ASPD/blob/27452c080a8078b4839b575529fc75dfe4c7d31d/docs/multimodel/results/aspd_v31_experiment_ab_integration.md) supplied upstream candidates. This sprint ran no new behavior benchmark and used only the heads already localized in GG.

## Precision recovery

The first 12-family pass used native eager BF16 with same-batch no-ops, plus an independent clean estimate whose batch size differed. The largest across-shape route L1 drift was 0.03849 in Gemma and 0.09617 in Granite. A substantial part was already present **before the receiver Q projection**. Its input L2 drift reached 1.609 and 3.855, respectively, and the projected Q slice drift reached 0.360 and 0.770. These data locate the problem upstream of the targeted softmax, while the earliest upstream operation was not localized.

The revised protocol held the full native forward geometry constant across independently run clean, mixed-companion, and intervened batches. Their clean Q and O inputs agreed exactly on the recorded cases. The independent 4-lane comparison remains in the raw records as a geometry stress test. The unchanged 10× resolution rule uses the independently measured clean floor under the geometry used for the intervention, FP32-vs-FP64 reference discrepancy, and, for V-to-O, BF16 perturbation-rounding error. The frozen-weight reference recomputes Q, K and V from the captured matrix inputs using FP32 with TF32 disabled and uses native RoPE, GQA, masking, scaling, and Gemma soft capping. Maximum FP32-vs-FP64 native-Q-edit route L1 discrepancies were 9.48e−7 and 2.02e−6, respectively. The clean native-to-reference route distributions differed by as much as 0.02033 and 0.02039. Native replay and reference effects are retained separately. A qualifying rank-one perturbation required the same sign in both.

## Q decomposition and recovery

The physical Q targets were Gemma L16 H4 and Granite L19 H24, at the exact continuation token. The frozen binary support is the recipient's. The active sum uses the donor-minus-recipient input direction projected through all recipient-active rank-one factors within the target head slice. Subtracting that sum from the actual native Q difference defines the remainder. It includes out-of-support and reconstruction differences. The complete reconstructed Q differed from the native difference by at most 4.8e−7 L2 in discovery. Combined active-plus-remainder replay recovers the full native route. Active and remainder recovery need not add to one because attention is nonlinear.

| Model | Top 1 | Top 2 | Top 4 | Top 8 | Top 16 | All active | Remainder only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma, 12-family fixed-geometry discovery | 3.5% | 4.6% | 6.6% | 8.1% | 9.5% | 12.6% | 83.9% |
| Granite, 12-family fixed-geometry discovery | 8.9% | 13.6% | 18.0% | 22.8% | 29.6% | 38.6% | 63.5% |

Recovery is the mean within-family ratio to the native effect, computed only where the native denominator passed 10× resolution. Each prefix was determined by signed contribution to the target head's native Q direction and routing contrast, with discovery-family recurrence. Matched arms use other recipient-active Q factors, the same number of realized factor writes, and the same perturbation norm. The Gemma locked group **Q/PRE:4312 + 4461** reproduced +0.0761 [0.0587, 0.0944] alternate-minus-selected routing mass on 48/48 fresh pairs, exceeding active learned comparisons by +0.0573 [0.0374, 0.0755] and norm controls by +0.0787 [0.0589, 0.1002]. It recovered 5.46% [4.30%, 6.69%] of the native effect. On the same fresh cohort all active recovered 19.3% and remainder alone 76.9%. The result qualifies the group under the fixed boundary. It does not promote the previously failed single PRE:4312 result.

The Granite locked group **Q/PRE:4312 + 1149 + 8083 + 1386** reproduced +0.2620 [0.1867, 0.3374] routing mass on all 48 fresh pairs. Its learned-control advantage was +0.1296 [0.0668, 0.2029], and its norm-control advantage was +0.2838 [0.2098, 0.3625]. It recovered 22.4% [16.8%, 28.2%] of the native effect. All active recovered 45.2%; the remainder alone recovered 54.0%. These are separate perturbations around the clean Q state. The data identify partial physical groups in both models, with the greatest single share of routing recovery attributable to their respective remainders.

The parent frontier tested isolated O write edits at the continuation, using only the measured entity-span head contribution to pick the O coefficient edit. Intervening native blocks stayed live. In Gemma, L15 O/MID:7994 affected the active L16 Q group and shifted the downstream route by +0.0201 [0.0049, 0.0360]. Selective restoration of the active Q group attenuated +0.00498 [0.00309, 0.00699] across 12 discovery families. The alternative O/MID:7171 had only four eligible families. In Granite, L18 O/MID:7171 produced +0.0357 [0.0312, 0.0400], with +0.00168 [0.00104, 0.00223] attenuation over four discovery families. The other Granite parent, O/MID:6608, did not produce a reliably positive routing shift. These are discovery-stage E3/E4 candidates through native layers, with input-level signed Q reads and matched controls in raw records. Neither O-parent pathway has independent confirmation.

The L16 Gemma content and routing candidates occupy a compatible receiver layer. The selective joint factorial was prepared, but the sprint stopped before a slot remained long enough for its deadline-bounded run. It therefore establishes no joint O-mediated effect. In Granite the verified routing and content groups operate at L19 and L22 respectively.

## Cross-token V → O and subsequent MLP reads

An intervention removes the source factor write `e_V u_V` at its annotated month token. Per-head post-softmax probabilities and native GQA map that edit into the concatenated O input. All other messages and native source Q, K and V remain fixed. The receiver change is the naturally supported physical coefficient `g_O v_O^T Δx_O`. The native replay checks the corresponding rounded change. Signed units below are receiver coefficient times write-factor norm divided by the archived matrix scale. Intervals resample independent families. “Resolved” is measured among selected-source, jointly active and controlled cases. Each model has 48 selected, V-supported prompt opportunities across 24 independent families.

| Model and verified receiver | Signed V → O [95% CI] | Resolved / eligible | Families | Advantage over active learned / equal norm |
|---|---:|---:|---:|---:|
| Gemma L16 O/MID:5801 | +0.04439 [0.04129, 0.04765] | 24/24 | 12 | +0.02079 / +0.04385 |
| Gemma L16 O/MID:5811 | +0.01076 [0.00978, 0.01174] | 48/48 | 24 | +0.00818 / +0.00596 |
| Gemma L16 O/MID:1261 | +0.00977 [0.00907, 0.01055] | 24/24 | 12 | +0.00192 / +0.00465 |
| Granite L22 O/MID:3821 | +0.01059 [0.00934, 0.01207] | 24/24 | 12 | +0.00763 / +0.00725 |

All eight control-advantage intervals have positive lower bounds. The floor, native rounding, active peer ID, and source and receiver anchors are attached to each record. Neither V→O edge is credited to a single head. The intervention aggregates only the head messages physically affected by the rank-one write. The Granite L22 content branch cannot feed the L19 Q receiver.

From each nominated O, a separate arm edits only that O write and lets the native gated MLP run. Restoring this one O write while the V message remains perturbed tests mediation. Gemma O/MID:5811 → Down/MID:5811 gave −0.001850 [−0.001990, −0.001716], with +0.001882 [0.001756, 0.002011] signed restoration attenuation across 24 families. Gemma O/MID:1261 → Down/MID:1261 gave −0.001137 [−0.001401, −0.000880], with +0.001185 [0.000961, 0.001406] attenuation across 12 families. Matching numerical IDs refer to distinct physical matrix factors. O/MID:5801 → Down/MID:3927 failed its learned comparison. Granite O/MID:3821 → Down/MID:2724 failed the learned comparison and its restoration interval spanned zero. The published graph retains those negative downstream tests.

### Same-context extension of the A motif

In the discovery cohort, the same-source removal of Gemma L15 Down/MID:7417 changed L16 V/PRE:1529 by −0.09016 [−0.09218, −0.08804] normalized units, resolved in 24/24 selected cases. Propagating only that measured V change to O/MID:5801 under fixed routing gave mean +0.00742 and 12/12 resolved joint cases. Matched learned and norm-staged O means were −0.00177 and +0.00050. The V-only clean restoration exactly reproduced the O input. This constitutes a same-context staged path witness. Intermediate native computations between Down and V were live. It is E3 bounded propagation followed by E2 receiver-local replay; the continuous path was measured on discovery and does not identify an exact direct cross-layer edge.

Granite L20 Down/MID:7417 removal changed its L22 V/PRE:1529 read by −0.07281 [−0.07612, −0.06974], resolved in 24/24 selected cases. Carrying only that change to O/MID:3821 gave +0.00143, with 0/12 rows exceeding the measured different-shape floor in that staged runner. Granite has a discovery Down→V read and an independently confirmed V→O edge. A staged end-to-end witness on the same Granite input still lacks numerical qualification.

```mermaid
flowchart LR
  GA["Gemma L15 Down MID:7417 · month"] -.->|"E3 discovery"| GV["L16 V PRE:1529 · month"]
  GV -->|"E2 +0.04439"| Oa["L16 O MID:5801 · continuation"]
  GV -->|"E2 +0.01076"| Ob["L16 O MID:5811 · continuation"]
  GV -->|"E2 +0.00977"| Oc["L16 O MID:1261 · continuation"]
  Ob -->|"E2/E4 −0.001850"| Db["L16 Down MID:5811 · continuation"]
  Oc -->|"E2/E4 −0.001137"| Dc["L16 Down MID:1261 · continuation"]
```

```mermaid
flowchart LR
  AA["Granite L20 Down MID:7417 · month"] -.->|"E3 discovery"| VV["L22 V PRE:1529 · month"]
  VV -->|"E2 +0.01059"| OO["L22 O MID:3821 · continuation"]
  OO -.->|"candidate failed control"| DD["L22 Down MID:2724 · continuation"]
```

The [graph and exact witnesses](aspd_v31_phase_iii_gg2_assets/graph.json) give physical IDs, token positions, canonical anchors, coefficients, floors, and evidence categories.

## Pairwise correspondence

The existing four-member Down/7417–V/1529 group had 48 nonzero confirmation prompts per member and remained intact under the same top-eight, normalized contribution-weighted, balanced cosine OT and complete-linkage cutoff 0.012002102680746701. A second discovery group includes Gemma L16 O/MID:5801 and Granite L22 O/MID:3821 and O/MID:6850. The first two have OT distance **0.0013514** and each independently supported roles as structural recipients of V/PRE:1529. Each had 24 nonzero confirmation prompts across 12 families. O/MID:6850 failed the discovery learned test and has no independent support audit. Therefore the whole group stays a Semantic OT candidate. O/MID:5811 was a singleton. Unmeasured or unmatched components are retained in the catalog. The corresponding fixed-routing V→O dependency is the strongest shared **structural** rank-one evidence. Equivalent semantic content, source-specific causal profiles across formats, and E6 functional interaction remain open. The old prospective transfer cohort was untouched.

[Q coverage figure](aspd_v31_phase_iii_gg2_assets/q-coverage.png)

## Reproduction and resources

All work used frozen v3.1 step 61,036 with manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The original three-model natural joint encoder, including SmolLM2, supplied PRE/MID gates. It used archived pools 552–553 for discovery and fresh joint pools 554–556 for confirmation. The 24 confirmation families were generated with new seed IDs, using only exact native geometry to select name blocks. The existing OT ground cost, matrices, rank and weights were preserved. No additional SmolLM2 causal or behavioral tests were run.

The [sealed assets](aspd_v31_phase_iii_gg2_assets) contain role coordinates, exact records, frozen candidate IDs, bootstrap summaries, independent confirmation, numerical checks and SLURM accounting. The confirmation joint encoding used one B200 and four CPUs for 4m46s. It waited for priority. The queue also delayed two late parent jobs; all held background jobs were left untouched. All 17 jobs reached COMPLETED; aggregate allocation was 812 GPU-seconds, with peak 3 GPUs and 8 CPU cores. The joint job waited 107 seconds, and the two late parent jobs waited 150 seconds each. See `slurm.psv` for the exact accounting.

Use the frozen `configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml` contract. Run `prepare_phase3gg2` with the original GG registration and `measure_phase3gg_joint` with the sealed background pools for the new cohort. Run `measure_phase3gg2 --mode q|v --fixed-geometry` using the paired preparation and joint artifact. Pass `--freeze` from the measured plan for independent outcomes. The [Slurm wrapper](../../../slurm/multimodel/aspd_v31_phase3gg2.sbatch) lists the complete command and environment. Additional wrappers run the same-context source and query-parent and Gemma factorial stages. To verify published archives, run `sha256sum -c SHA256SUMS` under the assets folder. Decompress JSONL with `gzip -dc` before checking its original measurement manifest. The repository's deterministic precision and existing native tests were executed as recorded under the release.
