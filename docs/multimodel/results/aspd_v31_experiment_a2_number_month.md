# A2. Number content in the day–month circuit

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

## Reproduction

Preparation uses the cached natural validation background and pinned tokenizers. The Slurm wrapper checks the source and preparation pins and uses one B200 and four CPU cores for up to 20 minutes. Run with a fresh output location and `MAX_POOLS=1` for the initial benchmark. Discovery uses all planned pools. Independent families require a sealed eligible discovery decision.
