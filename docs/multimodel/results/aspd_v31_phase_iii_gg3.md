# Phase III-GG3 · Final ASPD circuit integration

## How to present the evidence

Language models must combine information about **which source to read** with **what that source contains**. Multimodel ASPD allows us to ask which physical rank-one weights participate in those computations. The temporal circuit began with components sensitive to written day–month structure. The A experiments verified the Gate/MID:1117 → Down/MID:7417 motif and its continuation into PRE:1529 under a same-anchor boundary. A2 did not verify that this circuit carries the numerical day operand. In Gemma, B and B2 found specialized month-associated contributions at L14 Down/MID:27, 50 and 1383. Their confirmed effects were scoped to particular forms. AB established partial selective mediation through L15 Down/MID:7417 during removal of L14 Down/MID:27. The L19 and late L22 native corridor does not define an exact ASPD edge. [Integrated Phase II](https://github.com/ntvinh2005/multimodel-ASPD/blob/a2ed7ff06e0641f18ef6b68ab34c8b5bbc126456/docs/multimodel/results/aspd_v31_next_stage_mechanistic_discovery.md) · [AB evidence](https://github.com/ntvinh2005/multimodel-ASPD/blob/27452c080a8078b4839b575529fc75dfe4c7d31d/docs/multimodel/results/aspd_v31_experiment_ab_integration.md)

GG localized native routing and selective query restoration. GG2 moved the evidence to rank-one components. It independently confirmed cross-token V/PRE:1529 → O/MID edges in Gemma L16 and Granite L22, and two subsequent Gemma O to Down dependencies. The GG2 Q groups recover **5.46% in Gemma** and **22.4% in Granite** of native routing. All naturally active Q components recover 19.3% and 45.2%, while the remainder alone recovers 76.9% and 54.0%. Each number comes from an isolated intervention around clean Q. Recovery is nonlinear, so the percentages need not add. The remainder contains out-of-support effects and reconstruction differences. The present sprint uses these heads as frozen receiver boundaries and adds no behavioral qualification or broad native search. [Native reference](https://github.com/ntvinh2005/multimodel-ASPD/blob/7e3b361a6964e33e1fffd90e038df990671b9f8a/docs/multimodel/results/aspd_v31_phase_iii_gg.md) · [GG2 report and prior graphs](https://github.com/ntvinh2005/multimodel-ASPD/blob/34fee158be8b1d33cec1dddbfcf522c2f9d79b11/docs/multimodel/results/aspd_v31_phase_iii_gg2.md)

## G6 · Test whether routing and content meet at one Gemma O

The prepared GG2 factorial ran first. Across 12 discovery families the O/MID:5811 interaction term was +0.000163 [0.000064, 0.000308] in normalized O units. Restoring O during the joint edit changed the Down/MID:5811 response by −0.000415 [−0.000553, −0.000273] under the pilot sign convention. The V-only mean was smaller than its learned control in this pilot.

The full fixed-geometry factorial tested O/MID:5801, 5811 and 1261. It held the same physical V write across isolated and joint arms, recomputing all native routing for Q changes. In an alternate-source arm the V write starts at the source that the donor would select. Selected-source and unselected-source choices are distinct rows. Restoring Q reproduced the isolated V arm and restoring V reproduced the isolated Q arm exactly at the O write. The V-only response at selected O/5811 was +0.00872; the Q-only response was +0.00189. The learned-Q advantage interval [−0.00104, +0.00102] spans zero. At alternate O/5811 the V arm resolved only 7/12. O/5801 and O/1261 also failed at least one independent discovery guard. **None of the three qualified for a fresh joint-convergence test.** The individual V edges and the Q group's separate routing effect remain verified by GG2. Measured Q/V interactions do not establish functional composition.

## Precision and frozen decisions

All GG3 measurements use the existing v3.1 step 61,036 checkpoint, manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. Original joint BatchTopK includes Gemma, SmolLM2 and Granite. Original PRE and MID gates are replayed on the recipient. Unedited native messages and matrix reconstruction remainders are preserved by adding only the specified conditional edits.

GG3 uses independently run clean and mixed-companion comparisons with the same 14-lane geometry. Source and receiver positions are zero-based and attached to the exact canonical anchors. The protocol retains the independent 10× numerical floor. FP32 accumulation with TF32 disabled is checked against FP64 coefficient reads and native rounding at the measured matrix boundary. Q changes use native RoPE, masking, scaling and full softmax. V-only changes use clean routing and the actual GQA map. All statistical intervals resample families. Discovery scans are used for nominations, whereas fresh confirmation tests locked IDs and requires at least 12 coactive families, at least 90% resolution and positive advantages versus matched active and equal-norm controls. The separate G8 functional equivalence rule further requires both models to qualify and a paired response difference within ±0.10 of the resolved native donor contrast. The discovery and confirmation denominators are reported separately. [Frozen criteria](../../../configs/multimodel/aspd_v3/phase3gg3_rules.json)

## G7 · Granite complete staged transfer

On the 24-family cohort, L20 Down/MID:7417 removal at the selected month changed L22 V/PRE:1529 by **−0.07594 [−0.07965, −0.07225]** normalized units. This upstream segment is **E3 bounded causal propagation** through live native computations. It cleared 10× the floor in 22/22 controlled, coactive prompts from 12 families. Its paired magnitude advantages over the active learned and equal-norm controls were +0.06169 [0.05699, 0.06623] and +0.07383 [0.07033, 0.07745].

Passing only the measured V change along fixed native routing produced **+0.001709 [0.001355, 0.002051]** at L22 O/MID:3821. The learned margin was +0.001489 [0.001153, 0.001816], and the norm margin +0.001695 [0.001346, 0.002028]. The effect resolved in 20/22 controlled prompts (90.9%), from 12 out of the full 24 families. The stage replay held the upstream Down edit while restoring V. It recovered the clean O input exactly in every controlled row. This validates a same-context E3 → E2 path with a selective V restoration. It concerns the declared staged boundary. There may be other routes downstream of the original Down intervention.

The separate O/MID:3821 receiver scan did not re-nominate failed Down/MID:2724. The three discovery nominations were Gate/MID:2011, Up/MID:6850, and Down/MID:6850. The two 6850 receivers are separate physical factors, also distinct from the O/MID:6850 member of the old OT candidate group. Each outcome is assessed against an active O write, matched norm, and selective O restoration during V removal.

## G8 · Functional comparison

The primary contrast changes only the selected written month. It extracts the ungated donor V coefficient at the precise source token, retaining natural recipient support. It then passes the changed rank-one V write through fixed recipient routing. The gauge-invariant fraction measures the effect on the physical O readout divided by the independently resolved effect of transferring the full native donor V change at that source. Its signed interpretation is invariant to a factor sign flip. Source coefficient, realized write norm, attention mass, per-unit receiver gain, native remainder and control effects remain separate in the records.

| Contrast | Gemma O/MID:5801 | Granite O/MID:3821 | Interpretation |
|---|---:|---:|---|
| Selected month identity | −0.395 [−1.092, 0.287], 7/12 resolved | −0.136 [−0.340, 0.035], 7/12 resolved | Neither passed the controlled primary rule. |
| Written format, same month | +0.998 [0.923, 1.066], 11/12 resolved | +0.854 [0.771, 0.931], 12/12 resolved | Positive diagnostic in both. Granite passed the local controlled rule. Gemma had 11 resolved families, one below the prespecified minimum. |
| Change source assignment | +1.137 [−0.265, 3.158], 11/12 resolved | −0.075 [−0.723, 0.337], 7/12 resolved | Assignment-specific semantics remain unresolved. |
| Replace “dated” with “labeled” | −0.827 [−1.459, −0.239], 10/12 resolved | −0.196 [−0.344, −0.019], 7/12 resolved | Surface-label diagnostic retaining the literal date-looking text. |
| Change an unselected source month | +0.524 [0.394, 0.664], 7/12 resolved | +0.525 [−0.158, 1.283], 4/12 resolved | Substantial conditional variation under different source weights. |
| Change only the future queried entity | 0/12 resolved | 0/12 resolved | Source value is causally upstream of the changed query; fixed-routing transfer has no resolved donor gap. |

There were 48 possible prompts per model per contrast, with 12 coactive tested prompts per model for these nominated receivers. The paired primary equivalence test had only **four exact shared prompt/anchor pairs**. Gemma-minus-Granite recovery was −0.175 [−1.170, 0.872], outside the evidence needed for the ±0.10 equivalence criterion. Near-zero or unresolved natural responses were excluded **before** dividing by the donor gap. The strongest functional lead is response to date layout while the month is unchanged. The evidence supports a shared structural V→O dependency. Exact month identity, generic lexical content, and a shared semantic function remain unqualified. These diagnostics used a deterministic eligible donor month; non-temporal donors lacked a newly measured joint-support pool.

The original complete-linkage groups and cutoff 0.012002102680746701 were left intact. The relevant O pair remains Gemma O/5801 ↔ Granite O/3821, discovery distance 0.0013514, within a cluster also containing Granite O/6850. The latter lacks independent functional and support qualification. Gemma O/5811 remains a singleton. The original Down/7417–V/1529 four-member group met its GG2 catalog support counts. These facts do not promote either group to an E6 supernode. [Frozen OT and support catalog](https://github.com/ntvinh2005/multimodel-ASPD/blob/34fee158be8b1d33cec1dddbfcf522c2f9d79b11/docs/multimodel/results/aspd_v31_phase_iii_gg2_assets/semantic-ot/matching.json)

The four-family supplementary replay measured both the direct source-specific weighted message and next-token candidate margin. On alternate-source rows, the source-message change had native L2 0.0408 for Q-only, 0.1963 for V-only and 0.1989 for joint. The alternate-minus-original next-token logit margin changed by +0.0469, −0.0313 and +0.0469 respectively. These small descriptive values come from the same frozen interventions. They do not supply independent behavioral accuracy or proof of convergence.

### Pairwise evidence graph

```mermaid
flowchart LR
  subgraph src["Original four-member OT candidate group · support audited"]
    DG["Gemma L15 Down MID:7417"] -->|"E3 staged"| VG["Gemma L16 V PRE:1529"]
    DR["Granite L20 Down MID:7417"] -->|"E3 staged"| VR["Granite L22 V PRE:1529"]
  end
  subgraph dst["Original three-member OT candidate group"]
    OG["Gemma O MID:5801"]
    OR["Granite O MID:3821"]
    ON["Granite O MID:6850 · lacked independent qualification"]
    OG -.->|"OT distance 0.0013514"| OR
  end
  VG -->|"E2 cross-token"| OG
  VR -->|"E2 cross-token"| OR
  VG -->|"E2 separate local edge"| OS["Gemma O MID:5811 · OT singleton"]
```

Solid arrows depict already verified physical dependencies in their model-specific boundaries. The dotted OT relation is a correspondence candidate. No E6 relation was admitted by the independent functional test.

## Independently confirmed extensions

**Gemma staged content.** On GG3 prompts, L15 Down/MID:7417 → L16 V/PRE:1529 was −0.09130 [−0.09296, −0.08950] normalized units, resolved on 48/48 controlled prompts from all 24 families. The learned and norm advantages were +0.07188 and +0.06469. Under fixed routing the isolated V-mediated O responses were +0.007636 at O/5801, +0.001530 at O/5811, and +0.001403 at O/1261. All three cleared the independent and paired-control criteria, and the V restoration recovered the clean O input exactly. The previously verified O→Down edges are from GG2. The end-to-end influence of removing Down/7417 on those terminal Down projections was not estimated as one continuous effect.

**Granite downstream.** A separately edited L22 O/MID:3821 contribution changed L22 Down/MID:6850 by **+0.000326 [0.000260, 0.000393]**. All 24 controlled prompts from 12 families resolved. The absolute-effect advantages over active learned and norm controls were +0.000220 [0.000167, 0.000277] and +0.000250 [0.000176, 0.000328]. Restoring only O/3821 during the V intervention attenuated the signed Down response by +0.000320 [0.000257, 0.000382]. The Gate/MID:2011 receiver had only 11 coactive families and failed the control bounds. Up/MID:6850 passed the learned comparison but its norm advantage interval crossed zero. These outcomes qualify an O→Down read through the native residual and gated MLP under the declared O-only boundary. They leave direct Gate/Up mediation unresolved.

**Gemma routing parent.** L15 O/MID:7994 caused a downstream alternate-minus-original routing shift of +0.02102 [0.00972, 0.03192] with live native computations. The matched learned advantage was +0.01294 [0.00063, 0.02470] and the norm advantage +0.03014 [0.01874, 0.04086]. Restoring the recipient's active L16 Q/PRE:4312 + 4461 group during the parent intervention attenuated +0.003673 [0.002681, 0.004618]. The remaining route shift averaged +0.01734. This passed on 24 independent families, with 47/48 rows numerically resolved and a mean routing floor of 6.09e−8. It establishes **E3 bounded propagation and E4 partial mediation**, with a group-level causal role. It does not confirm a direct O→Q matrix edge, equivalent roles for the two Q members, or convergence at a particular O.

**Granite routing parent.** L18 O/MID:7171 produced +0.02358 [0.01815, 0.02848] routing change with +0.005026 [0.003365, 0.006647] attenuation during Q-group restoration. Active and norm comparisons were positive and all 16 eligible rows exceeded the floor. Only eight independent families had fully eligible entity-span, support and control data, below the frozen 12-family guard. This leaves the Granite routing parent as a candidate with limited new support.

| Model and tested path | Signed endpoint [95% family interval] | Resolved / controlled | Independent families | Learned / norm advantage | Mean floor or restoration |
|---|---:|---:|---:|---:|---:|
| Gemma Down/7417 → V/1529 → O/5801 | +0.007636 [0.006865, 0.008362] | 24/24 | 12 | +0.005901 / +0.005404 | 5.18e−5; exact V restore |
| Gemma Down/7417 → V/1529 → O/5811 | +0.001530 [0.001359, 0.001708] | 46/48 | 24 | +0.001210 / +0.001122 | 5.10e−5; exact V restore |
| Gemma Down/7417 → V/1529 → O/1261 | +0.001403 [0.001290, 0.001511] | 22/24 | 12 | +0.001222 / +0.001037 | 8.05e−5; exact V restore |
| Granite Down/7417 → V/1529 → O/3821 | +0.001709 [0.001355, 0.002051] | 20/22 | 12 | +0.001489 / +0.001695 | exact V restore |
| Granite O/3821 → Down/6850, O-only | +0.000326 [0.000260, 0.000393] | 24/24 | 12 | +0.000220 / +0.000250 | 2.34e−11; attenuation +0.000320 |
| Gemma O/7994 → Q group, route readout | +0.02102 [0.00972, 0.03192] | 47/48 | 24 | +0.01294 / +0.03014 | 6.09e−8; attenuation +0.003673 |

The Q-parent endpoint is an attention-mass contrast. Content endpoints are signed coefficient changes times write-factor norm divided by the archived matrix scale. The exact token coordinates, clean activations, per-prompt floors and restoration arms are in the [presentation witnesses](aspd_v31_phase_iii_gg3_assets/witnesses.json). They should be used for a worked example. The table gives cohort means.

## Worked witnesses for a presentation

**Granite, new GG3 measurements on one exact prompt**

> Carla dated the register 27 September 1989.
> Xavier dated the register 11 November 2006.
>
> Xavier's register was dated in the month of

The selected month is native token **26** and the continuation is **45**. The clean O/3821 read was −0.35825 and the clean Down/6850 read was −0.82971 in raw coefficient units. With L20 Down/7417 removed, the normalized V/1529 change was −0.07999. Transferring that V-only change shifted O/3821 by +0.004743, against learned +0.0000863, norm +0.0000900 and floor 0.000116. Restoring V returned the O read to clean. A separate O-only intervention on this same prompt shifted Down/6850 by +0.000597. During direct V removal, the Down response went from +0.002168 to +0.001305 when O/3821 was restored. This is an exact-anchor witness for both measured segments. The terminal Down response to the original L20 Down removal was not measured as one uninterrupted native intervention.

**Gemma, independently confirmed GG2 V-to-MLP witness**

> The inspection for Rosa was dated 26 March 1992.
> The inspection for Noah was dated 14 June 2013.
>
> The month on Noah's inspection was

The selected month is native token **27** and the continuation is **42**. Removing its V/1529 write changes O/5811 by +0.009089, above its 0.000192 floor. The isolated O-only arm changes the Down/5811 read by −0.001396. The corresponding learned and norm shifts were +0.000202 and +0.000122. The V-only and O-restored V arms give terminal changes of +0.000273 and +0.001728. Their difference aligns with the negative O-only contribution, illustrating why the signed restoration statistic and the absolute distance to the clean terminal state can differ. The exact [witness records](aspd_v31_phase_iii_gg3_assets/witnesses.json) retain both interventions, all active IDs, and the opaque anchors.

## Evidence-annotated circuits

```mermaid
flowchart LR
  G14["Gemma L14 Gate MID:7417 · historical"] -->|"E2 AB"| B27["L14 Down MID:27 · month"]
  U27["L14 Up MID:27 · historical"] -->|"E2 AB"| B27
  B27 -->|"E3/E4 partial AB"| A15["L15 Down MID:7417 · month"]
  B27 -.->|"native L19/L22 corridor scoped to B/AB"| late["L22 native retrieval readout"]
  B2["L14 Down MID:50 and :1383 · separate B2 branches"] -.->|"form-specific source interventions"| late
  G15["L15 Gate MID:1117 · historical A"] -->|"E2 A"| A15
  A15 -->|"E3 GG3 staged"| V16["L16 V PRE:1529 · month"]
  V16 -->|"E2 cross-token"| O5["L16 O MID:5801 · continuation"]
  V16 -->|"E2 cross-token"| O1["L16 O MID:5811 · continuation"]
  V16 -->|"E2 cross-token"| O2["L16 O MID:1261 · continuation"]
  O1 -->|"E2/E4 GG2"| D1["L16 Down MID:5811 · continuation"]
  O2 -->|"E2/E4 GG2"| D2["L16 Down MID:1261 · continuation"]
  R["L15 O MID:7994 · continuation"] -->|"E3/E4 partial GG3"| Q16["L16 Q PRE:4312 + 4461 · continuation"]
  Q16 -.->|"Q/V convergence did not qualify"| O1
```

```mermaid
flowchart LR
  G20["Granite L20 Gate MID:1117 · historical A"] -->|"E2 A"| D20["L20 Down MID:7417 · month"]
  D20 -->|"E3 GG3 staged; live L21"| V22["L22 V PRE:1529 · month"]
  V22 -->|"E2 cross-token with V restoration"| O22["L22 O MID:3821 · continuation"]
  O22 -->|"E2/E4 GG3"| D22["L22 Down MID:6850 · continuation"]
  O22 -.->|"failed confirmation controls/support"| GU["L22 Gate MID:2011 / Up MID:6850"]
  Q19["L19 Q PRE:4312 + 1149 + 8083 + 1386 · continuation"] -->|"E2 frozen rank-one group"| R19["native H24 routing readout"]
```

![Slide-ready Gemma and Granite ASPD circuit cards](aspd_v31_phase_iii_gg3_assets/circuit-cards.png)

**Presentation takeaway.** The strongest shared finding is a structural source-to-continuation circuit that uses the same PRE gate identity at V, measured in two different physical layers, and different physical O receivers. The source-side day–month-sensitive path and downstream MLP clients are now causally traceable at rank-one resolution. A substantial Q remainder and the failed O convergence test limit how much of selection the current decomposition explains. Keep the candidate OT match separate from the two model-specific verified graphs. The evidence presently warrants neither a universal month-identity carrier nor a jointly verified routing–content mechanism inside one O component.


## Reproducibility and allocation

[Release artifacts](aspd_v31_phase_iii_gg3_assets) include the graph, measured prompts, exact intervention rows, frozen target nominations, tests and checksums. All 16 Slurm jobs completed. They consumed 821 allocated GPU-seconds with a peak of 3 GPUs and 8 CPU cores. The fresh joint job waited 402 seconds and ran for 277 seconds. Its initial Slurm estimate was outside the sprint, but it backfilled. The last intervention finished at 05:17:41 EST. Both pre-existing held jobs and the unreleased prospective-transfer cohort were left untouched.

Preparation used fresh semantic-family seeds and selected exact native geometry before measuring outcomes. Joint pools 557–559 used the original three-model encoder. GPU replays used original source weights at the frozen revision. The parent restoration diagnostic changes only the specified active Q-group slice under its own native propagation boundary. The optional decomposition of the Q remainder into support-switch and reconstruction parts was outside the executed measurements.

Use the following commands inside the published worktree, with local absolute paths to the pinned artifacts and Hugging Face cache. The per-run manifests record exact revisions, job IDs, checkpoint and data seals. In the checkpoints below, `$new` contains fresh GG3 artifacts. `$old` contains the original GG discovery cache.

```bash
cfg=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml

python -m aspd.multimodel.cli.prepare_phase3gg3 --config "$cfg" \
  --registration "$old/registration" --output "$new/confirmation"
python -m aspd.multimodel.cli.measure_phase3gg_joint --config "$cfg" \
  --prepared "$new/confirmation" --registration "$old/registration" \
  --background "$background" --output "$new/joint-confirmation"
python -m aspd.multimodel.cli.measure_phase3gg3 --config "$cfg" \
  --prepared "$old/gg_discovery-shape" --joint "$old/joint-discovery" \
  --mode convergence --model gemma --output "$new/convergence-gemma-discovery"
python -m aspd.multimodel.cli.measure_phase3gg3 --config "$cfg" \
  --prepared "$new/confirmation" --joint "$new/joint-confirmation" \
  --mode downstream --model granite --plan "$new/nomination" \
  --output "$new/downstream-granite-confirmation"
python -m aspd.multimodel.cli.measure_phase3gg3 --config "$cfg" \
  --prepared "$new/confirmation" --joint "$new/joint-confirmation" \
  --mode staged --model granite --output "$new/staged-granite-confirmation"
python -m aspd.multimodel.cli.measure_phase3gg3 --config "$cfg" \
  --prepared "$new/confirmation" --joint "$new/joint-confirmation" \
  --mode functional --model gemma --output "$new/functional-gemma-confirmation"
```

Use `--mode downstream --model granite` with the sealed `$old` discovery cache to reproduce nominations, then call `adjudicate_phase3gg3 --freeze` before opening independent downstream outcomes. The wrapper `slurm/multimodel/aspd_v31_phase3gg3_parent.sbatch` records the independent O-parent replay invocation and uses the fixed GG2 Q groups. Local validation ran `pytest -q tests/test_phase3gg3.py tests/test_phase3gg2.py tests/test_phase3n_native.py`. Each published compressed JSONL record is deterministic gzip. Run `sha256sum -c SHA256SUMS` in the release directory and use `gzip -dc` to verify the original record bytes against their individual sealed manifests.
