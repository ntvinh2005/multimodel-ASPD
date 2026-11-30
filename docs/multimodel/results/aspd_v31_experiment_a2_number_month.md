# A2. Number content in the day–month circuit

**Finding.** In all three models, a written-month-sensitive component drives a branch that activates for linked day–month forms, including same-surface product codes and nonadjacent “day N of Month.” We varied the earlier number without changing the month and edited the number-span message at candidate attention sites. Neither the selected ASPD O write nor the whole native O projection carried enough controlled evidence to establish transmission of the preceding numerical value through this branch.

The test holds the written month and every other native recipient token fixed while changing the earlier numeral. Natural readouts may respond to the two changed digit tokens or their numerical interpretation. A reliable donor effect would establish transmission through the edited path. It would leave representation invariance across numeral notations as a further question.

## Historical constraints and candidate path

Experiment A measured both local links in 12 fresh families. At the aligned month, MID:1117 usually fires for the written month, and the MID:7417 and PRE:1529 responses depend on the ordinary day-before-month order. Earlier O/MID:7419 receives a causal context signal that failed the independent selective role comparisons. SmolLM2's historical O/7419 is at L09, later than its L08 Down/7417; this physical instantiation cannot transmit number content into that Down receiver.

| Model | First month-position component | Down readout | Downstream readout |
|---|---|---|---|
| Gemma | L15 Gate/MID:1117 | L15 Down/MID:7417 | L16 V/PRE:1529 |
| SmolLM2 | L08 Up/MID:1117 | L08 Down/MID:7417 | L10 K/PRE:1529 |
| Granite | L20 Gate/MID:1117 | L20 Down/MID:7417 | L22 V/PRE:1529 |

A strict audit of Experiment A's archived held-out day changes fits four matched families per role after requiring identical recipient native token ID and index. The calendar/warehouse mean changes in signed normalized Down/7417 contribution are +0.02461/+0.02560 for Gemma, +0.01461/+0.01928 for SmolLM2, and −0.08583/−0.10681 for Granite. These are contextual observations. The preceding numeral's token identities changed. [Experiment A and exact records](https://github.com/ntvinh2005/multimodel-ASPD/blob/37e92418ce74a2d8eba6f0e3c472d7872e6a0bcd/docs/multimodel/results/aspd_v31_experiment_a_contextual_modulation.md)

## Discovery and replay

The fresh factorial crosses three two-digit days with two written months in ten independent families. The main contrast changes the tens digit and its reciprocal. A secondary contrast preserves the tens digit. Same-surface code, same-numeral paraphrase, quantity, month-only, reversed, alternate ordinal spelling, numeric format, and number–nonmonth controls expose structural and wording sensitivity. Twelve months appear across the discovery prompts. Each tokenizer supplies an audited native number span. A pair is excluded from the primary factorial if any nonnumeral native token differs or the recipient token moves. The code controls preserve the measured numeral token IDs but can have a different index.

The run measures raw projection, binary support, continuous activation, signed coefficient, and normalized writes at exact canonical numeral and month boundaries. Joint encoding uses the original three frozen checkpoints, 2,048 anchors per pool, and natural BatchTopK with 32 selected rows per anchor per bank in aggregate. A small same-anchor Taylor audit targets the two historical local links. Its sign convention is independent of the replay delta sign.

For the missing incoming path, the bounded scan inspects covered native O matrices no earlier than three layers before Down, including the historical O/7419 layer where it precedes Down. It reconstructs each native eager attention input, holds the recipient probability row fixed, and inserts each equal-length donor value at its corresponding number token. The selected rank-one O change is the read of this modified O input, times its fixed write direction. The intervention then injects just this selected O write at the recipient month. Archived representative candidates are ranked by jointly active families and median O-projection response. The native replay clamps other matrix writes, lets recipient residual addition, normalization, and the Down input's Gate and Up calculations recompute, and optionally propagates the changed rank-one Down contribution toward the terminal readout. Restoring this Down write leaves the source edit and direct residual route in place. The terminal SmolLM2 readout is K, which does not measure transferred V content. These observations can qualify a bounded edited path. Wider attention-mediated corridors are outside this first test.

The independent direction contrast is toward the clean donor Down value for a fixed month, averaged within each family. An alternate number should exceed same-number wording, active learned same-matrix, and matched-norm controls while both endpoints have natural support, identity replay is exact, and the target response exceeds clean native disagreement. Directional success in only one month, weak controls, or insufficient joint support leaves number transfer unresolved. A restoration response must exceed measured disagreement to support Down mediation.

## Nine-family benchmark

Slurm job 53452329 completed A2 discovery pool 525 (nine families, 153 prompts). Its driver took 251.13 seconds and peaked at 64.87 GB of GPU allocation and 6,047,148 KiB of host RSS. The pool measurement took 3.69 seconds after checkpoint load. The three model-specific attention and replay scans took 9.51 seconds in aggregate. The 486 replay rows have exact recipient-identity and clamped outside-write parity.

| Model | Nominated individual O write | Down, first month donor-directed normalized change [95% family CI] | Outcome |
|---|---|---|---|
| Gemma | L13 O/MID:7417 | +0.002808 [−0.000294, +0.006351] | Same-number code control exceeds the target by +0.005191 [0.001518, 0.008578]. |
| SmolLM2 | L08 O/MID:8033 | −0.000045 [−0.000105, +0.000013] | Five resolved families for the first month, seven for the second. Matched-norm advantages are negative in both. |
| Granite | L18 O/MID:2279 | +0.000665 [0.000282, 0.001085] | Matched-norm comparison spans zero. The effect falls below the measured native backend floor. |

None passed the joint controls. This motivates one diagnostic of whether the native O change is distributed outside the nominated rank-one write. The diagnostic keeps the same selected physical O layers and the same strict recipient routing and source-token edits. It changes the entire native O projection's response to the selected number-span donor. Every other recipient write keeps the earlier replay boundary. It measures projection cast disagreement against an FP32 linear reference and separately propagates that disagreement to provide a receiver-wise numerical floor. This is an exact specified native O edit followed by a bounded downstream response. It cannot itself establish which individual factors carry the response.

Natural gates and profiles from pool 525 are reused after verifying the benchmark seal and exact anchor coverage. The diagnostic adds the originally planned tenth family in pool 526. Historical matched learned directions are reused only when their original active comparison is present, then rescaled to the appropriate realised native write norm. The independent reserved split remains unmeasured.

## Numeric sensitivity at the actual month position

Across the ten discovery families at the aligned month, MID:1117 fired in all measured written-month forms, including month-first and quantity constructions. It remained off in the nonmonth lexical control. MID:7417 and PRE:1529 fired for day–month expressions, for the same expression called a code, and for the nonadjacent form “day N of Month.” Both were off at the actual month anchor in the reversed order, month-alone, and “N items in Month” controls. This supports sensitivity to a number–month or day-field structure shared by these forms. The distance and grammatical relation interventions differ together, so neither property is independently identified.

The mean absolute ungated normalized shift in Down/7417 when the day changes was smaller than the same-number paraphrase and same-surface code shifts in Gemma, SmolLM2 and Granite. SmolLM2's K/1529 read responded more strongly to day changes, which localizes an observational difference in a key projection. The isolated rank-one result does not identify a cause for that stronger K change.

| Model | Day changes, Down | Same-day paraphrase, Down | Same-surface code, Down | Day changes, terminal |
|---|---:|---:|---:|---:|
| Gemma | 0.01922 | 0.03232 | 0.08749 | 0.01578 |
| SmolLM2 | 0.01107 | 0.04371 | 0.04251 | 0.05976 |
| Granite | 0.03413 | 0.08310 | 0.06354 | 0.02341 |

Each value is the ten-family mean absolute contrast of the normalized ungated projection at the actual month anchor. The day change replaces the tens digit. The controls are observational perturbations of the text and have different scopes.

For “The appointment is scheduled for 10 June,” the shared month anchor is `99e8ceebc4b3637db318cb53d7ecc4565f899d0f3335a084228364f6fe26e661`. Gemma uses native numeral positions 7–8 and month position 9. SmolLM2 and Granite use numeral positions 6–7 and month position 8. Changing 10 to 23 preserves all other native tokens at those positions. Its donor anchor is `cf8179ba2347698e9746c541f3cf192b3ad990adc92256de6c026b06f49958b3`.

| Model | 1117 → Down same-anchor Taylor E and normalized w at 10 June | Down → terminal same-anchor Taylor E and normalized w |
|---|---:|---:|
| Gemma | +0.201048, 0.161539 | +1.211337, 0.050534 |
| SmolLM2 | −6.797675, 0.116263 | +0.997406, 0.019370 |
| Granite | −1.325466, 0.092567 | +1.902275, 0.057102 |

The benchmark's native incoming-message screen nominated Gemma L13 H0, SmolLM2 L08 H29 and Granite L18 H12 by the largest mean L2 norm of the fixed-routing numeral swap at their selected O layers. Their mean total attention mass to the numeral span was 0.708, 0.106 and 0.247. This measures the value contribution at each recipient head. The replay tested a joint edit spanning all heads' value contributions at the nominated O site.

```mermaid
flowchart LR
    N["Two native numeral tokens"] -->|"Fixed-routing V donor at month"| O["Gemma L13 O / Smol L08 O / Granite L18 O"]
    O -.->|"Specified O edit with bounded replay"| D["Down/MID:7417"]
    L["Month-position MID:1117"] -->|"Same-anchor Taylor and A causal evidence"| D
    D -->|"Historical causal link, A2 restoration tested"| T["Gemma L16 V / Smol L10 K / Granite L22 V · PRE:1529"]
```

## Whole native O diagnostic

The run reused the sealed nine-family benchmark, added family 10 under its planned natural background pool, and tested 180 whole-O rows per model. All 540 whole-O rows reproduce clean identity, outside-write clamps and the native attention input exactly at stored precision. The numeric comparisons below use signed normalized writes oriented toward the natural donor. The first and second month slots aggregate distinct month identities drawn within each family. Confidence intervals are percentile intervals from 4,000 family-level bootstrap resamples. We resolve donor directions only when the natural clean gap exceeds the receiver-specific numerical floor, retaining the eligible counts below.

| Model and edited O | First month effect [95% CI], n | Second month effect [95% CI], n | After subtracting floor, first / second mean | Versus norm, first / second mean |
|---|---:|---:|---:|---:|
| Gemma L13 O | +0.01373 [0.00171, 0.02563], 10 | +0.01154 [−0.00547, 0.02517], 9 | +0.01143 / +0.00927 | +0.00403 / +0.00330 |
| SmolLM2 L08 O | −0.00107 [−0.00296, 0.00083], 8 | −0.00017 [−0.00135, 0.00093], 10 | −0.00252 / −0.00137 | −0.00250 / −0.00155 |
| Granite L18 O | +0.00170 [0.00008, 0.00319], 10 | +0.00183 [0.00042, 0.00311], 9 | −0.00001 / −0.00093 | −0.00119 / −0.00023 |

No O-to-Down test met the discovery rule. Gemma's first-month estimate is positive before the numerical floor comparison. The interval for that floor-adjusted comparison crosses zero [−0.00028, +0.02318], as do both norm comparisons and the matched learned, same-number code, and same-number paraphrase comparisons. In SmolLM2, the norm and same-number controls exceed the number swap. Its matched active learned arm covers four of ten families, so a favorable result would still have required more learned-control coverage. Granite's positive raw result in both month slots becomes inconclusive after the floor and norm comparisons. Same-tens donor effects at Down are inconclusive in both slots in every model.

Gemma is the clearest case of sensitivity to the earlier numeral-span message. Zeroing the two numeral-slot values before the same fixed-routing aggregation reduces Down on the first-month contrast by −0.07552 [−0.08459, −0.06727]. SmolLM2 responds in the opposite signed direction +0.00772 [0.00514, 0.01019], and Granite's estimate includes zero. This is a message removal with a different magnitude from the numeral exchange. It establishes sensitivity under the declared replay boundary and remains compatible with an input carrying wording, digit features, or a positional cue. It cannot distinguish an encoded operand from those alternatives. Gemma’s terminal V shifts away from the first-month donor by −0.00715 [−0.01299, −0.00205]. It therefore provides no positive corroboration of the number-response direction at Down.

| Model | Mean projected cast disagreement propagated to Down | Mean clean backend disagreement at Down | Terminal attenuation after clean Down restoration, beyond numerical floor [95% CI] |
|---|---:|---:|---:|
| Gemma | 0.000345 | 0.00244 | −0.000077 [−0.00104, +0.00090] |
| SmolLM2 | 0.000140 | 0.00150 | −0.001175 [−0.00145, −0.00089] |
| Granite | 0.000254 | 0.00223 | −0.001128 [−0.00140, −0.00086] |

The restoration diagnostic subtracts the receiver-specific floor from the reduction in absolute terminal response. Negative estimates indicate that attenuation did not clear the floor. No tested O-dependent terminal response established mediation through Down/7417. Historical receiver-local causality between Down/7417 and the later V or K remains supported under Experiment A's intervention independently of how this number-span signal arrives.

## Functional interpretation and stopping point

| Hypothesis | Status | Evidence |
|---|---|---|
| H1. Any preceding number suffices | Insufficient as an account of support | Ordinary number–month and nonadjacent day-field forms fire, while “N items in Month” does not. |
| H2. Number–month order | Supported as a structural correlate | Gate support is lost at the month token on reversal in all three models. Position, syntax, and relative distance remain intertwined. |
| H3. Preceding numerical identity | Unresolved | Fixed-token-position day changes affect clean reads, but the controlled cross-number patches fail and digit identity still changes with numerical value. |
| H4. Composing numerical and month identity | Unresolved | Tested incoming O paths do not support the distinct numerical contribution or Down-mediated delivery to the terminal readout. |
| H5. Context-conditioned date representation | Narrow calendar interpretation weakened | The same local support appears with a product-code interpretation. Context-dependent read magnitude exists and is compatible with broader structural processing. |
| H6. Lexical or syntactic feature | Best current account | MID:1117 tracks the tested written months, and Down/7417 and PRE:1529 are selective for linked preceding-day and written-month forms across paraphrases and same-surface codes. |

The best-supported partial algorithm is sensitivity to a written month, followed by a local branch that selects forms where a preceding number is linked to that month, with a causal effect on a later value projection in Gemma and Granite or a key projection in SmolLM2. The observation and the local causal links generalize across models. How the model determines the linkage, and whether it uses a separate numerical representation to do so, remain unresolved. The fixed-routing diagnostic tested a bounded set of physical O sites, with clean support, one bounded residual corridor, and clamped external branch writes. Other sites, parallel attention paths, and changes to routing remain open. The experiment tested internal structure directly and did not measure task-level behavioral competence or demonstrate day retrieval. Twenty-four independent families stay reserved because no candidate met the pre-confirmation discovery rule.

## Reproduction

Both jobs used the frozen ASPD v3.1 three-model step 61,036 checkpoint with manifest SHA-256 `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. Seed 172651, all model and tokenizer revisions, gate protocol, source dtype, backend version, and validation split are recorded in the configuration and run manifest. The natural background seal is `b83d21e7cbdc2fd666bfbf61e469152e3ab72a871e61224172734492e3e96fa1`. Preparation contains 170 discovery and 408 reserved prompts, with disjoint natural pools. The measured prompts include all exact shared anchors, token indices and tokenizer-native IDs.

| Stage | Slurm | Source commit | Seal | Wall / driver | Peak allocated GPU / driver RSS |
|---|---|---|---|---|---:|
| Rank-one benchmark | 53452329 | `c2d67d339685b4a1dd6b98ded2454f6fe2a760d6` | `6a7057cdf76179de0059aaa2e9459c34d2c199406b3fd14bed32ce2305c6a10d` | 4:23 / 251.13 s | 60.42 GiB / 5.77 GiB |
| Native O diagnostic | 53453656 | `5898c64e349d5ecffdafc4d80862822f5e872038` | `264d05936b0212cf7de0eb8c3b68ca41a018214259de2a389598903339f9b8f5` | 3:24 / 200.26 s | 56.35 GiB / 5.78 GiB |

Both allocations used one B200, four CPU cores, and a 32 GiB memory request. The first run measured 5,184 profiles, 486 intervention rows, and 12 same-anchor Taylor records. The final seal contains 5,760 profiles, 1,080 intervention rows, and the same 12 Taylor records. Reuse avoids remeasuring valid natural profiles and rank-one observations for nine families.

The linked discovery artifacts contain the raw compressed inputs and outputs, summaries, Slurm accounting, and checksums. Original manifests hash the uncompressed JSONL. The archive checksum file hashes the actual distributed files. The prepared manifest also records hashes for the independent inputs, whose text was excluded from the bundle. [Measured artifacts and checksum index](aspd_v31_experiment_a2_number_month_assets/checksums.sha256)

Use the pinned source checkout at each stage and a fresh output path. The sample commands assume the site's pinned model cache, natural background pool path, and the repository virtual environment. `PY` should be the absolute path to that Python interpreter.

```bash
CONFIG=configs/multimodel/aspd_v3/temporal_experiment_a2.yaml
"$PY" -m aspd.multimodel.cli.prepare_temporal_number_month \
    --config "$CONFIG" --background "$BACKGROUND" --output "$PREPARED"

# c2d67d339685b4a1dd6b98ded2454f6fe2a760d6 on the allocated worker
"$PY" -m aspd.multimodel.cli.measure_temporal_number_month \
    --config "$CONFIG" --background "$BACKGROUND" --prepared "$PREPARED" \
    --output "$BENCHMARK" --max-pools 1

# 5898c64e349d5ecffdafc4d80862822f5e872038 on the allocated worker
"$PY" -m aspd.multimodel.cli.measure_temporal_number_month \
    --config "$CONFIG" --background "$BACKGROUND" --prepared "$PREPARED" \
    --reuse-benchmark "$BENCHMARK" --output "$DIAGNOSTIC"

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" -m pytest -q \
    tests/test_temporal_number_month*.py tests/test_temporal_context_attention.py \
    tests/test_temporal_context_roles.py
"$PY" -m aspd.multimodel.cli.summarize_temporal_number_month \
    --run "$DIAGNOSTIC" --output "$A2_SUMMARY"
"$PY" -m aspd.multimodel.cli.audit_temporal_number_month_profiles \
    --run "$DIAGNOSTIC" --output "$A2_SUMMARY/month-anchor-audit.json"
```

The original prepared-manifest seal is `1c84a0536e10ae82e134240fc4b0480ec154e175b24caae4f2315e1393222dac`. To regenerate, use the original natural-pool seal, preparation source commit, and pinned tokenizers, comparing artifact checksums as the seal includes preparation elapsed time. The Slurm launch template checks the clean source and supplied manifest pins and sets the pinned offline Hugging Face cache. Sixteen local tests passed, including fixed routing, exact identity and clamp behavior, fp32 projection reference and floor logic. [Slurm launcher](../../../slurm/multimodel/aspd_v31_experiment_a2_number_month.sbatch)
