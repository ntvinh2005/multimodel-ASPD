# Experiment A · Context-dependent interpretation

A written month activates an early component in all three models, including when the same word serves as a warehouse label. With a number before the month, two additional components engage. Removing the early write changes the native gated MLP computation, and removing the MLP readout's rank-one write changes a later value or key projection. Both exact local connections replicate in 12 fresh matched families. These experiments identify lexical and order-sensitive processing in the tested sequence.

Attention carries earlier wording into a separate output component. Selective role transfer through that component fails confirmation against same-role paraphrases and norm-matched perturbations. Gemma has a reproducible route from its earlier O write through the nominated Down component, but changing O toward the opposite role moves Down away from its natural donor. The evidence supports a common local dependency and distinct, context-sensitive inputs. The identity of the information written toward later attention and the full computation of calendar interpretation remain open.

## Archived evidence

Experiment A used frozen ASPD v3.1 step 61,036. The original matched contrasts held the ending day–month expression constant while changing the preceding context. At the aligned expression boundary, all twelve model-specific component/readout rows below had active binary support in every one of the 18 calendar/warehouse pairs. Continuous gate values are shared across models. The contrast in native rank-one magnitude can nevertheless differ by model and matrix.

| Source O component | Calendar minus warehouse normalized rank-one magnitude | Matched family 95% interval |
| --- | ---: | ---: |
| Gemma L13 O/MID:7419 | +0.14316 | [0.125, 0.163] |
| SmolLM2 L09 O/MID:7419 | +0.12710 | [0.117, 0.137] |
| Granite L20 O/MID:7419 | +0.14131 | [0.131, 0.153] |

On these same pairs, DOWN/MID:7417 rank-one magnitude goes down in Gemma (−0.07988), up in SmolLM2 (+0.04263), and up in Granite (+0.16563), while MID:7417 continuous gate rises by +0.02117 in the group mean. Gate firing or continuous activation therefore gives a different account from the native component contribution.

The following paths join retained Taylor edges only within an exact anchor and model. Each role has three measured independent families for this graph archive slice. Edge means condition on both edges being retained.

| Model | Path at the expression end | Calendar family recurrence · w₁, w₂ | Warehouse family recurrence · w₁, w₂ |
| --- | --- | --- | --- |
| Gemma | L15 Gate/MID:1117 → L15 Down/MID:7417 → L16 V/PRE:1529 | 3/3 · 0.15358, 0.05710 | 3/3 · 0.13541, 0.05961 |
| SmolLM2 | L08 Up/MID:1117 → L08 Down/MID:7417 → L10 K/PRE:1529 | 3/3 · 0.09044, 0.02013 | 3/3 · 0.08146, 0.02380 |
| Granite | L20 Gate/MID:1117 → L20 Down/MID:7417 → L22 V/PRE:1529 | 2/3 · 0.06374, 0.07097 | 3/3 · 0.06622, 0.06472 |

A second Gemma path starts at L14 Gate/MID:7417 and reaches the same L15 Down and L16 V. It recurs in 3/3 measured calendar and 3/3 warehouse families, with first-edge means 0.05762 and 0.07239. The source working group in a wider archive found this same retained first edge across repeated query suffix variants. The suffix variants share the causal source prefix. Experiment B studies a different recipient of this Gate component. The shared identity supplies a hypothesis for future exact comparisons.

Single-source removal from the original native forward already produced the following total responses at the original expression end. These are historical replay records. For each row, six independent short-prompt families had nonzero numeric readout effects in each role. The removal allowed the rest of the original model to respond.

| Model | Removed source | Receiver | Mean normalized change, calendar | Mean normalized change, warehouse |
| --- | --- | --- | ---: | ---: |
| Gemma | L13 O/MID:7419 | L15 Down/MID:7417 | 0.004424 | 0.003365 |
| Gemma | L13 O/MID:7419 | L16 V/PRE:1529 | 0.001759 | 0.000550 |
| SmolLM2 | L09 O/MID:7419 | L10 K/PRE:1529 | 0.004221 | 0.000411 |
| Granite | L20 O/MID:7419 | L20 Gate/MID:1117 | 0.000466 | 0.000144 |
| Granite | L20 O/MID:7419 | L20 Down/MID:7417 | 0.009295 | 0.002785 |
| Granite | L20 O/MID:7419 | L22 V/PRE:1529 | 0.000349 | 0.000343 |

SmolLM2's O write occurs after its L08 Gate/Up and Down receiver candidates. Its one lawful motif receiver under the O intervention is L10 K. Gemma has an earlier O and Granite's O precedes the same-layer MLP. The archive covers six independent source families for the exact comparison. Longer-distractor variants reuse those source prefixes. Original O removal had inconsistent query effects, and the joint seed removal had a small positive mean effect in Gemma short calendar prompts (+0.0625 nats on the original correct-minus-alternative retrieval margin, 3/6 positive). Original short field-2 performance was 18/18 calendar and warehouse in Gemma, 17/18 and 16/18 in Granite, and 9/18 in each role in SmolLM2 against the 9/18 baseline. [Original Phase 2 report](https://github.com/ntvinh2005/multimodel-ASPD/blob/cc36e5857066f0d9930f5edd87e0f8fe28f51021/docs/multimodel/results/aspd_v3_1_temporal_phase2.md).

### Lexical and positional controls from the existing measurements

The recovered coefficient arrays contain 18 independent archived families for each row below. These counts refer to shared gate support at exact aligned token positions. The archived non-calendar instructions explicitly label the same expressions as warehouse identifiers, document labels, arbitrary codes, or quantities followed by surnames.

| Expression and readout position | MID:1117 | MID:7417 | PRE:1529 | MID:7419 |
| --- | ---: | ---: | ---: | ---: |
| Day then month, at month, in each of five roles | 18/18 | 18/18 | 18/18 | 18/18 |
| Month alone, at month in a calendar prompt | 18/18 | 0/18 | 0/18 | 18/18 |
| Month then day, at the month in a code prompt | 18/18 | 0/18 | 0/18 | 18/18 |
| Month then day, at the day in a code prompt | 0/18 | 0/18 | 0/18 | 18/18 |
| Number then person, place, or arbitrary label, at the name in each code control | 0/18 | 0/18 | 0/18 | 0/18 |
| Day then month, at the day in a calendar prompt | 0/18 | 0/18 | 0/18 | 15/18 |
| Day then month, at the day in each of four non-calendar prompts | 0/18 | 0/18 | 0/18 | 0/18 |

For example, the original prompt ends the recorded value with “23 July” in both calendar and code contexts. In the reversed code control “July 23,” 1117 fires at “July” and stops at “23,” while 7417 and 1529 are inactive at both labeled positions. Substituting the number or month in the ordinary code format retains all four support gates in 18/18. O/7419's mean normalized magnitude for a calendar month alone is 0.174, 0.104, and 0.193 in Gemma, SmolLM2, and Granite, compared with 0.208, 0.160, and 0.186 at the full day–month endpoint. In the original calendar prompts its support is already present at the day in 15/18 cases, before the native causal computation can access the upcoming month. Pool-wide BatchTopK still selects support jointly with other anchors, potentially including later tokens from the same prompt. The archived inactive rows do not identify their ungated projections. The new profiling measures those projections, including at the first field.

The best-supported distinction in this archive is lexical month response (1117), response specific to the tested number-before-month surface (7417 and 1529), and a separate contextual or feature response (O/7419) that can occur before the two-field expression is complete. Month identity, number identity, a composition algorithm, and a semantic-role operation remain separate hypotheses. The explicit “calendar date” cue still covaries with role. The first-field behavior could reflect anticipation of a date or lexical priming from that cue. [Position-resolved archive statistics](aspd_v31_experiment_a_contextual_modulation_assets/archive-position-summary.json).

![Shared gate support and model-specific normalized O/7419 contributions across measured position controls. Whiskers give 95% matched-family bootstrap intervals.](aspd_v31_experiment_a_contextual_modulation_assets/archive-position-controls.png)

### Independent natural support

In a separate extraction of 100,352 natural test anchors across 313 source documents, MID:1117–MID:7417 cofire at 25 anchors across 18 documents and MID:7417–PRE:1529 at 28 anchors across 19 documents. Independent position permutations conditional on document gate counts give 0.31 and 0.26 expected cofirings, respectively. MID:7419 and MID:7417 jointly fire at 13 anchors from only two Stack Exchange documents, versus 4.66 expected under that baseline. The restricted natural coverage weakens a broad contextual-role interpretation of MID:7419. The counts are gate-level observations from a separate test extraction. The model-specific rank-one writes and direction of causal transfer remain separate claims. [Natural support audit](aspd_v31_experiment_a_contextual_modulation_assets/natural-support-audit.json).

The [archived path and exact audit](aspd_v31_experiment_a_contextual_modulation_assets/archive-audit.json) contains the exact model, anchor, source context, gate IDs, Taylor quantities, and independent-family summaries.

## Design for the missing tests

The sealed preparation contains eight discovery numerical/lexical families (176 prompts, three joint pools) and 12 confirmation families (264 prompts, four joint pools). The original day–month surface differs across the two splits and from the historical rows screened by the preparation. Prose templates differ across splits. The main role and paraphrase pairs share a canonical expression boundary and identical native token IDs over the complete target expression within each model. An offset-based audit verified all 24 discovery and 36 confirmation family/model sets. Roles cover dates, crate locations, document references, person references, and arbitrary two-field labels. Calendar and warehouse have additional shared-cue prefixes, reversed order, month alone, number–non-month pair, numerical format, and first-value edits. The paired comparisons hold the prompt suffix fixed. Absolute token indices differ by one to four tokens in the plain and cue-conflict calendar/warehouse arms. Confirmation's calendar/warehouse paraphrase pairs have identical completion token indices in all three models. The prompt comparisons do not establish behavioral comprehension of each new prompt. Roles still require different prose. Month-only controls repeat some full prompts across numerical families, so there are 174 and 258 distinct full texts in the 176 and 264 rows. The primary family intervals describe numerical and lexical variation over the tested templates.

We measure the ungated projection `vᵀx`, the signed coefficient `e = g(vᵀx)` under binary support `g`, continuous gate values, and the absolute normalized write `|e|‖u‖₂/σ` at the first field, month token where eligible, and whole expression boundary. When the end of the month and the expression coincide, they are an alias within one case. Family-level role contrasts compare across and within independent wording. The absolute across-role contrast should exceed within-role paraphrase variation, replicate with shared conflicting lexical cues, and have consistent polarity across wording before it supports role interpretation. Same-number non-month controls and month-only/reordered forms distinguish lexical sensitivity and word order from a conjunction of fields. A positive composition contrast on 7417 requires the day–month response to exceed month-only and number–non-month alternatives, alongside causal evidence that the upstream 1117 write contributes. This is a test of local composition, with separate evidence needed to establish parsing or number identity.

The exact native boundary admits only one rank-one source edit, at the original aligned token. Gate and Up are live whole native calculations only inside the target Down input operation. Other layer projection writes remain at clean values. Residual additions and normalization remain live at the receiving token. At a declared intermediate Down site, the boundary propagates the changed part of the nominated rank-one Down write while clamping other contributions and native reconstruction differences to clean output. The restoration arm returns the Down rank-one write to clean under the same O perturbation and leaves the direct residual path live. Readout follows native compute order and uses frozen clean binary support. New replay exports give signed intervened-minus-clean responses to support donor-direction analyses. Historical exact magnitudes retain their published interpretation.

Cross-role interchange and within-role paraphrase interchange require active O support on both donor and recipient before applying the edit. Receivers are measured under both unconditional and active-support accounting. Zero-removal, removal at half strength, matched-norm directions, and up to two same-matrix active controls establish numerical and generic-coupling checks. Controls are ranked on discovery by joint support and normalization-matched source strength and are fixed before proceeding to confirmation. No-op drift and disagreement with the independently captured native baseline are evaluated for each receiver. A nonzero effect alone does not qualify. Evidence for selective role transmission requires cross-role donor edits to beat the paraphrase and norm controls, move the target internal coefficient toward its natural donor role, and exceed the measured arithmetic disagreement. A measurable reduction under Down restoration, with unchanged intended O perturbation, supports mediation only inside the declared boundary.

A separate source-span replay uses the native eager attention weights at each model's O layer. It preserves the recipient's routing, swaps only the role-clause value message into the expression-end receiver, and compares against a same-role donor, matched-norm direction, and common-scaffold removals where available. It records the backend-dependent baseline disagreement and clean attention reconstruction error. Reusing the exact clean gate support from the sealed profile avoids a different BatchTopK outcome. The procedure isolates a selected value message at the O input. It cannot determine which earlier component produced the selected values by itself.

## Three-family native pilot

Job 53442829 completed the first fixed discovery pool. It used one B200, four CPU cores, 4:22 Slurm wall time, 61.96 GB peak GPU allocation, and about 5.77 GiB peak process RSS. The driver recorded 245.2 seconds total, with 2.5 seconds for the joint pool and component capture. Loading the frozen checkpoint dominated the elapsed time. The pilot produced 2,262 profile rows and 156 causal readout rows over 66 prompts, three numerical/lexical families, and all three models.

All replay rows measured zero no-op drift and zero changes outside the declared native write boundary. The largest independent clean-capture versus replay baseline disagreement was `3.84e-7` normalized. All candidate and receiver pairs were active in the causal subset, and both role donors were active. Each chosen local removal exceeded the measured baseline disagreement. The following table averages the two plain role prompts within each family before averaging families.

| Model | Exact 1117 → Down/7417 normalized coefficient change | Exact Down/7417 → PRE:1529 normalized coefficient change |
| --- | ---: | ---: |
| Gemma | 0.15818 | 0.09119 |
| SmolLM2 | 0.08851 | 0.02000 |
| Granite | 0.08598 | 0.05520 |

The exact effects support influence within the native gated MLP and downstream residual paths. The pilot does not yet distinguish calendar interpretation from this strong sequence-sensitive local operation.

The O/7419 removals also change active receivers in the declared boundary. The plain-role mean magnitude is 0.00489 into Gemma Down, 0.00324 into Granite Down, and 0.00054 into SmolLM2 K. Opposite-role donor patches move the Gemma Down coefficients away from their natural donor values in both wording families. Gemma V's mean absolute response to that patch falls from 0.00090 to 0.00028 in plain wording and from 0.00113 to 0.00037 in cue-conflict wording when the designated Down write is restored. The associated matched-norm effects are larger than the original patch response. The restoration result indicates a local route within the boundary, with insufficient selectivity for a role transfer interpretation. In Granite, the Down donor patch moves toward the natural donor and beats the within-role patch and norm control in plain wording. The within-role paraphrase effect is larger in cue-conflict prompts. In SmolLM2, the tested K response is smaller than its active same-matrix peer and the norm control.

The first-field MID:7419 activation contrast from the explicit archive cue does not recur in this pilot. Both roles have zero support there across all three wording arms. Their ungated native O projections still differ in several cells, with sign or magnitude changing across wording. At the month, the O contribution remains larger in calendar than warehouse in this three-family pilot. This difference is compatible with context-dependent lexical processing as well as role sensitivity. Independent confirmation and better wording controls are needed for a broad role claim.

![Three-family differences for O/7419 and absolute receiver responses to cross-role, same-role and norm-matched changes.](aspd_v31_experiment_a_contextual_modulation_assets/pilot-role-controls.png)

The sealed pilot manifest SHA-256 is `78cdfbf2cf519bd058eb5c2316219fa2ef9ca41e655efb631609bfb2542c3677`. The full discovery run reuses its exact pool 512 component and control-candidate measurements after checking the sealed preparation, background-anchor order, arm identities, and artifact hashes. Discovery then selects controls across all eight groups. Its native causal observations replay the three pilot families under those newly selected controls to keep comparable forward geometry. [Pilot manifest](aspd_v31_experiment_a_contextual_modulation_assets/pilot-manifest.json), [exact pilot records](aspd_v31_experiment_a_contextual_modulation_assets/pilot-causal.jsonl.gz), [checksummed original pilot source](aspd_v31_experiment_a_contextual_modulation_assets/pilot-source.tar.gz).

## Eight-family discovery and frozen confirmation

Job 53444240 completed in 3:16 on one B200 and four CPUs. The driver recorded 188.4 seconds and 61.97 GB peak GPU allocation. It reused the compatible 2,262 pilot component observations, measured the two remaining joint pools, and reran the causal cases with the controls selected from all eight families. Output covers 176 prompts, 6,032 profile rows, and 416 exact receiver rows. No-op and outside-write changes remained exactly zero. The maximum normalized clean-capture disagreement remained `3.8314e-7`. All 16 recipient prompts per tested wording were jointly active for each candidate edge.

| Model | 1117 → Down, exact magnitude | Down → PRE:1529, exact magnitude | O/7419 contributes more in calendar at the month |
| --- | ---: | ---: | --- |
| Gemma | 0.17124 | 0.09795 | +0.03672 plain, +0.04696 paraphrase, +0.06619 shared cues |
| SmolLM2 | 0.09983 | 0.02171 | +0.07647 plain, +0.05747 paraphrase, +0.03457 shared cues |
| Granite | 0.09363 | 0.05967 | +0.05447 plain, +0.16375 paraphrase, +0.03995 shared cues |

The local intervention magnitudes in the table use plain wording. Both local edges also exceed the numerical floor in all shared-cue cases. The calendar/warehouse O magnitude difference is positive in every wording stratum with a positive family interval. Its plain-role gap exceeds the average within-role paraphrase gap in Gemma and SmolLM2. Granite's corresponding difference is −0.00020 with a 95% interval of [−0.01008, +0.00946]. The first-field MID:7419 support difference from the explicit calendar label archive again disappears in the discovery plain and shared-cue prompts. At the first field the ungated O projection contrast is still measurable in the plain conditions, independently of its absent write.

| Primary receiver | Wording | Opposite-role patch magnitude | Same-role paraphrase magnitude | Norm-matched magnitude | Signed response toward natural donor |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma Down | Plain | 0.003680 | 0.003159 | 0.002249 | −0.003680 |
| Gemma Down | Shared cues | 0.006772 | 0.006687 | 0.004570 | −0.006772 |
| SmolLM2 K | Plain | 0.000674 | 0.000285 | 0.001020 | +0.000163 |
| SmolLM2 K | Shared cues | 0.000306 | 0.000353 | 0.000477 | −0.000250 |
| Granite Down | Plain | 0.003018 | 0.002513 | 0.000934 | +0.003018 |
| Granite Down | Shared cues | 0.001848 | 0.003685 | 0.000903 | +0.001597 |

Gemma's O donor write moves Down away from the response of the natural donor across both wordings. Under this exact boundary that O component can oppose the natural role difference instead of reproducing it. SmolLM2's K response has weaker magnitude than the norm control and changes donor direction across wordings. Granite's Down effect is strongest under the plain role contrast and in shared cues its same-role paraphrase changes the coefficient more. Granite's one qualified same-matrix peer is active in 8/8 families. Its median applied removal norm is only 7.6% of the nominated O removal in plain wording and 4.6% with shared cues. A raw advantage over that peer does not address generic coupling at comparable strength.

In Gemma, restoring Down attenuates the terminal V response to O donor substitution in both wording samples. The mean absolute reduction is 0.000340 in plain prompts and 0.000629 in shared-cue prompts. The terminal V response to norm-matched controls is still larger than the O donor substitution response. These two outcomes support a bounded physical dependency and weaken selective role transmission. Granite restoration lacks this attenuation pattern. SmolLM2's O comes after Down.

The independent confirmation keeps the same protocol and the discovery-frozen same-matrix controls. It counts an independent numerical/lexical family once per paired role comparison, requires both paired recipients active where appropriate, and measures a per-case numerical floor at least as large as the discovery maximum. Role transfer must move the coefficient toward its natural donor and exceed the paired same-role and matched-norm reactions, with positive family bounds in both wording groups. Linked controls and restoration also retain their own qualification outcomes. This decision record was written before confirmation measurements. [Frozen confirmation criteria](aspd_v31_experiment_a_contextual_modulation_assets/frozen-confirmation-criteria.json), [frozen same-matrix controls](aspd_v31_experiment_a_contextual_modulation_assets/frozen_controls.json).

![Eight-family role contrasts and candidate versus control receiver effects.](aspd_v31_experiment_a_contextual_modulation_assets/discovery-role-controls.png)

The sealed discovery result SHA-256 is `162c89358191d4d43351a5ed02e8532069549c7c9545527f31f3a7bd246c4d53`. [Discovery manifest](aspd_v31_experiment_a_contextual_modulation_assets/discovery-manifest.json), [measured component profiles](aspd_v31_experiment_a_contextual_modulation_assets/discovery-components.jsonl.gz), [exact interventions](aspd_v31_experiment_a_contextual_modulation_assets/discovery-causal.jsonl.gz).

## Independent role confirmation

Job 53445285 measured all 12 held-out families, 264 prompts, four joint pools, 9,048 positional component measurements, and 624 exact replay rows. The same discovery controls were retained. The driver took 210.3 seconds in 3:40 Slurm wall time and used 62.06 GB peak GPU allocation. The replay held local no-op and off-boundary drift at zero. Its maximum normalized clean-capture disagreement was `5.747e-7`.

The new structural controls reproduce literal-month selectivity. MID:1117 is active at the written month in 12/12 plain calendar and 12/12 plain warehouse prompts, with the month alone or either ordering. In each role, MID:7417 and PRE:1529 have support in 12/12 ordinary day–month prompts and 0/12 month-only, reversed, or number–non-month controls. Changing the preceding day retains the three gates in 12/12. Numerical alternate date forms sometimes activate 7417 and 1529, so the result is a strong surface selectivity under the tested controls. None of these controls identifies the input carrying the preceding number or the encoded identity of either field.

O/7419's gate behaves differently outside the standard form. At the month in month-only or reversed-order inputs, MID:7419 is active in 12/12 calendar and 0/12 warehouse prompts, while 1117 is active in both. The prototype's early response at the first number again does not carry over to plain role text, with zero support in both roles. The role-association criterion based on O rank-one magnitude at the ordinary expression end passes only in SmolLM2. Gemma's clean role effect changes sign under held-out paraphrases, with mean −0.01539 and interval [−0.02368, −0.00905]. Granite shows positive calendar magnitude contrasts in all wording groups, but its plain role gap is smaller than the within-role wording variability (−0.09082, [−0.09484, −0.08684]). SmolLM2's corresponding gap is +0.00599, [0.00074, 0.01098].

Both exact local structural links pass in all three models. All 24 recipient prompts per wording and edge show a jointly active above-floor effect, for 12 independent families. The table reports the average normalized removal magnitude across plain calendar and warehouse prompts. The subtraction of the tiny numerical floor changes none of the displayed digits at this precision.

| Model | 1117 → Down, normalized magnitude [95% interval] | Down → PRE:1529, normalized magnitude [95% interval] |
| --- | ---: | ---: |
| Gemma | 0.18405 [0.17349, 0.19373] | 0.10087 [0.09811, 0.10318] |
| SmolLM2 | 0.11100 [0.10377, 0.11733] | 0.02859 [0.02766, 0.02945] |
| Granite | 0.10515 [0.09913, 0.11054] | 0.06461 [0.06268, 0.06645] |

No model passes the frozen downstream role-selectivity criteria.

| Primary receiver | Direction of cross-role O substitution | Decisive comparison |
| --- | --- | --- |
| Gemma L15 Down/MID:7417 | Away from the natural donor in both wordings (−0.00605 plain, −0.00124 shared cues) | The donor direction fails. In shared-cue contexts, the same-role paraphrase effect is larger by 0.00227. |
| SmolLM2 L10 K/PRE:1529 | Toward the donor (+0.00040 plain, +0.00020 shared cues) | Norm control is larger in plain prompts by 0.00048. The same-role or norm contrasts fail to clear all intervals. |
| Granite L20 Down/MID:7417 | Toward the donor (+0.00056 plain, +0.00173 shared cues) | Same-role paraphrase is larger in both wordings (by 0.00449 plain and 0.00130 shared cues). Granite's one qualified peer gives a larger effect per unit of applied write in plain prompts, while cue-conflict peer support covers only seven fully paired families. |

Gemma's restoration of Down reduces the terminal V response to cross-role O substitution by 0.000460 in plain [0.000351, 0.000572] and 0.000081 in shared-cue prompts [0.000031, 0.000136]. The same restoration also attenuates the terminal V response to O removal across both wordings. The direct residual path remains live. This supports mediation through the designated Down contribution in the tested Gemma boundary. Granite fails attenuation, and the nominated SmolLM2 O comes after Down. Gemma's attenuated O response still moves its primary Down receiver away from the natural donor.

![Independent role confirmation compares new paraphrases with candidate and control interventions.](aspd_v31_experiment_a_contextual_modulation_assets/role-confirmation-controls.png)

The sealed role result SHA-256 is `0c722cca1ee9080cf01622867fe352f0ea357c4dd61412e644fde0a877b1e4cd`. [Confirmation manifest](aspd_v31_experiment_a_contextual_modulation_assets/role-confirmation-manifest.json), [frozen-rule verdict and intervals](aspd_v31_experiment_a_contextual_modulation_assets/role-qualification.json), [positional profiles](aspd_v31_experiment_a_contextual_modulation_assets/role-confirmation-components.jsonl.gz), [exact interventions](aspd_v31_experiment_a_contextual_modulation_assets/role-confirmation-causal.jsonl.gz).

## Discovery of an upstream attention message

Job 53444746 measured 96 receiver cases across eight discovery families, all three models, and plain and shared-cue wordings. It used one B200 and four CPU cores for 4:43, with 56.52 GB peak GPU allocation. The native eager replay reconstructed the attention product exactly and every no-op was zero. Its largest normalized disagreement with the separately captured clean O readout was 0.002914. This difference is substantially larger than the main role replay's same-backend discrepancy and is measured separately.

Holding the recipient's attention routing fixed, replacing the selected role-clause value message moved the O/7419 coefficient toward the opposite-role native donor in every measured discovery recipient for each model. Every signed motion exceeded its measured eager-versus-cached disagreement. The controls below compare the change against a message drawn from a paraphrase of the same role and a norm-matched perturbation at the same native receiver.

| Model | Wording | Opposite-role message | Same-role paraphrase | Norm-matched direction |
| --- | --- | ---: | ---: | ---: |
| Gemma | Plain | 0.02985 | 0.00979 | 0.00500 |
| Gemma | Shared cues | 0.07062 | 0.01764 | 0.02079 |
| SmolLM2 | Plain | 0.03904 | 0.01491 | 0.00407 |
| SmolLM2 | Shared cues | 0.01735 | 0.01163 | 0.00245 |
| Granite | Plain | 0.03896 | 0.05787 | 0.01652 |
| Granite | Shared cues | 0.03752 | 0.01002 | 0.01451 |

Gemma and SmolLM2 meet the later preregistered coverage and paired-effect criteria when applied retrospectively to these discovery families. Granite fails the plain same-role comparison. In SmolLM2 the shared-cue span removal also affects O more than the distinct role-clause message substitution on average (0.04952 vs 0.01735). The interventions differ in size and scope. This shows that the lexical cue region contributes even though all prompt roles share its text. Its contextual value or the amount read can differ.

The pre-rounding sum of the per-head projected message changes nominates Gemma L13 H3, SmolLM2 L09 H2, and Granite L20 H4 as the most recurrent contributors. These zero-based heads have the largest absolute projected effect in 32/32, 31/32, and 31/32 discovery recipients respectively. The exact intervention changed the selected message across all heads. The head scores decompose that intervention linearly at the receiving component, and an isolated single-head or rank-one V intervention remains untested.

This upstream experiment uses the same gate supports as the native role measurements, but its causal boundary stops at the O coefficient. Evidence that a prefix message changes O is distinct from evidence that interchanging O transmits the same role to the downstream motif. The independent upstream test freezes the prefix, receiver, control and numerical qualification rules before using held-out outputs. [Upstream discovery manifest](aspd_v31_experiment_a_contextual_modulation_assets/prefix-discovery-manifest.json), [exact prefix records](aspd_v31_experiment_a_contextual_modulation_assets/prefix-discovery.jsonl.gz), [frozen upstream criteria](aspd_v31_experiment_a_contextual_modulation_assets/frozen-prefix-confirmation-criteria.json), [head nominations](aspd_v31_experiment_a_contextual_modulation_assets/prefix-head-nominations.json).

## Independent attention-content confirmation

Job 53446685 measured 144 receiver cases in 12 fresh families across all three models. It used one B200 and four CPUs for 4:42, with 56.86 GB peak GPU allocation. The role and prefix qualifiers used independent discovery-frozen decisions. Prefix replay reused the held-out role profile's exact clean support and did not encode any new pools.

All 48 recipient O slots per model were active, and no-op and eager attention reconstruction discrepancies were exactly zero. The largest independent eager-versus-saved O disagreement in confirmation was 0.00237 normalized. The frozen threshold was at least 0.002914 normalized, the maximum observed in discovery. Each row below reports the 12-family mean and 95% interval for the comparison that blocked qualification, with the frozen floor subtracted.

| Model | Plain wording | Shared-cue wording |
| --- | --- | --- |
| Gemma | Cross-role minus norm −0.00081 [−0.00237, +0.00077] | Cross-role minus same-role −0.01450 [−0.01497, −0.01407] |
| SmolLM2 | Passes the three criteria. Cross-role minus same-role +0.01018 [+0.00723, +0.01344]. | Cross-role minus same-role −0.00346 [−0.00461, −0.00232] |
| Granite | Cross-role minus same-role −0.08819 [−0.09017, −0.08615] | Cross-role minus same-role −0.02650 [−0.02879, −0.02429] |

No model meets the full two-wording criterion. Both Gemma and SmolLM2 have 48/48 donor-directed O changes above each case's measured backend discrepancy. In shared cues, an O receiver responds at least as strongly to replacing the role clause with a new paraphrase of the same role. Granite's isolated role-clause effect is also sensitive to wording and frequently smaller than both controls. This limits the common interpretation to a real prefix-to-O value content dependency, with stronger plain-role selectivity in SmolLM2 under this protocol.

The fixed discovery head nominations replicate unevenly. Gemma L13 H3 and SmolLM2 L09 H2 are the largest analytic contributors in all 48 held-out recipients in each model. The shares of summed absolute projected change are 59.1% and 61.0% for Gemma, and 65.5% and 67.6% for SmolLM2, in plain and shared-cue wording. Granite L20 H4 is largest in 5/24 plain and 23/24 shared-cue recipients, suggesting a less stable route under the tested wording. Only the all-head value message was directly manipulated. Which rank-one V factors write these messages, and whether changing Q/K selects the source span, remain unresolved.

The sealed attention result SHA-256 is `eb278b77b1ec247248001dadca55fc10a3c8fc75c52ab4a5ec9e54244f2c8a4a`. [Prefix confirmation manifest](aspd_v31_experiment_a_contextual_modulation_assets/prefix-confirmation-manifest.json), [frozen-rule verdict and intervals](aspd_v31_experiment_a_contextual_modulation_assets/prefix-qualification.json), [exact receiver records](aspd_v31_experiment_a_contextual_modulation_assets/prefix-confirmation.jsonl.gz).

## Model-specific paths and role hypothesis

The local 1117 → Down → 1529 links have retained same-anchor Taylor and exact replay evidence. The additional Gemma L14 Gate path has Taylor evidence. The prefix-to-O arrows show the isolated native fixed-routing value-content tests. Dotted arrows show bounded responses to O perturbations through the admitted native operations. Selective role transfer failed its independent criteria.

### Gemma

```mermaid
flowchart LR
    C["Earlier role clause"] -->|Fixed-routing value edit| O["L13 O/MID:7419 at expression end"]
    A["L14 Gate/MID:7417 at expression end"] -->|Taylor| D["L15 Down/MID:7417 at expression end"]
    G["L15 Gate/MID:1117 at expression end"] --> D
    D --> V["L16 V/PRE:1529 at expression end"]
    O -.-> G
    O -.-> D
    O -.-> V
```

### SmolLM2

```mermaid
flowchart LR
    G["L08 Up/MID:1117 at expression end"] --> D["L08 Down/MID:7417 at expression end"]
    D --> K["L10 K/PRE:1529 at expression end"]
    C["Earlier role clause"] -->|Fixed-routing value edit| O["L09 O/MID:7419 at expression end"]
    O -.-> K
```

### Granite

```mermaid
flowchart LR
    G["L20 Gate/MID:1117 at expression end"] --> D["L20 Down/MID:7417 at expression end"]
    D --> V["L22 V/PRE:1529 at expression end"]
    C["Earlier role clause"] -->|Fixed-routing value edit| O["L20 O/MID:7419 at expression end"]
    O -.-> G
    O -.-> D
    O -.-> V
```

## Competing explanations

| Hypothesis | Classification |
| --- | --- |
| 1117 responds to a lexical month class | Supported across the tested names, order, and roles. A representation of numerical month identity remains untested. |
| Down/7417 combines the preceding number and a month expression | The written day–month surface and exact native 1117 dependence replicate. The path delivering the preceding number and the information in the Down write remain unmeasured. |
| PRE:1529 prepares a later attention computation | The Down write causally changes the value or key coefficient at the same anchor. The later recipient and its operation remain unidentified. |
| O/7419 conveys contextual role | A causal prefix-content path to O exists at fixed routing. The same-role control and wording effects leave a unique semantic-role interpretation unsupported. |
| O/7419 selectively modulates the motif by role | Gemma's Down restoration establishes bounded physical mediation. All models fail the independent selective downstream role tests. |
| The responses follow surface patterns | Lexical and order-sensitive processing explain much of the structural motif. Earlier prompt wording causally alters the separate O path. Both role information and lexical priming are compatible with the restricted upstream observations. |

## Reproducing the preparation and audits

Run commands in the isolated Experiment A checkout. The preparation reads cached tokenizers only. All three models participate in every natural 2,048-anchor BatchTopK pool with dictionary size 8,192 and K = 32. Cache pools 512–514 supply discovery backgrounds and 536–539 supply confirmation, under the original pinned natural validation stream.

```bash
RT=/blue/thai/share/multimodel-ASPD/repo/.codex_runtime
PY=/blue/thai/share/multimodel-ASPD/repo/.venv/bin/python
BG="$RT/experiment-c-intervals/artifacts/checkpoint-run-v1/background-pools"
CFG=configs/multimodel/aspd_v3/temporal_experiment_a_context_roles.yaml
export HF_HOME=/blue/thai/vinhnguyen1/multimodel-ASPD/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

"$PY" -m aspd.multimodel.cli.prepare_temporal_context_roles \
  --config "$CFG" --background "$BG" \
  --previous-examples "$RT/temporal-phase2-experiment-a-export/matched_anchor_coverage.csv" \
  --output "$RT/example-a-new-preparation"

"$PY" -m aspd.multimodel.cli.audit_temporal_context_archive \
  --archive "$RT/temporal-phase2-experiment-a-export" \
  --output "$RT/example-a-new-archive-audit"

OMP_NUM_THREADS=2 "$PY" -m pytest -q \
  tests/test_temporal_context_roles.py tests/test_temporal_context_attention.py
```

The sealed preparation manifest SHA-256 is `75a8df09dc1eaf20a04f02382ad7c094b4ecd98e368801a36ebae79544c92dd4`. The natural background cache manifest SHA-256 is `b83d21e7cbdc2fd666bfbf61e469152e3ab72a871e61224172734492e3e96fa1`. Checkpoint manifest SHA-256 is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. Output manifests contain hashes, revisions, split and pool IDs, runtime, and source fingerprints. The exact observations include canonical anchors and native positions. The existing reports and caches were kept in their original locations.

The native drivers run inside a single-GPU allocation with no more than four CPU cores. The Slurm templates check the exact source and input manifest hashes. The direct commands below use the existing sealed inputs and new output directories.

```bash
PREP="$RT/temporal-experiment-a-role-design-v1-sealed"
PILOT="$RT/temporal-experiment-a-role-pilot-v1"
DISC="$RT/temporal-experiment-a-role-discovery-v1"
HOLD="$RT/temporal-experiment-a-role-confirmation-v1"
CRIT=docs/multimodel/results/aspd_v31_experiment_a_contextual_modulation_assets/frozen-confirmation-criteria.json

"$PY" -m aspd.multimodel.cli.measure_temporal_context_roles \
  --config "$CFG" --prepared "$PREP" --background "$BG" \
  --split discovery --reuse-pilot "$PILOT" --output "$RT/example-a-new-discovery"

"$PY" -m aspd.multimodel.cli.measure_temporal_context_attention \
  --config "$CFG" --prepared "$PREP" --measurement "$DISC" \
  --output "$RT/example-a-new-prefix-replay"

"$PY" -m aspd.multimodel.cli.measure_temporal_context_roles \
  --config "$CFG" --prepared "$PREP" --background "$BG" \
  --split heldout --cohort "$DISC" --output "$RT/example-a-new-confirmation"

"$PY" -m aspd.multimodel.cli.qualify_temporal_context_roles \
  --criteria "$CRIT" --input "$HOLD" --output "$RT/example-a-new-qualification"

"$PY" -m aspd.multimodel.cli.measure_temporal_context_attention \
  --config "$CFG" --prepared "$PREP" --measurement "$HOLD" \
  --output "$RT/example-a-new-prefix-confirmation"

"$PY" -m aspd.multimodel.cli.qualify_temporal_context_attention \
  --input "$RT/example-a-new-prefix-confirmation" --role-measurement "$HOLD" \
  --criteria docs/multimodel/results/aspd_v31_experiment_a_contextual_modulation_assets/frozen-prefix-confirmation-criteria.json \
  --output "$RT/example-a-new-prefix-qualification"
```

The five A jobs completed with zero exit codes and consumed 20:43 total B200 wall time. Each used one B200 and four CPUs, with a maximum recorded GPU allocation of 62.06 GB. The sources started from commit `44f043f88a4eefff9145e8c7a98efe20a614a8c3` plus the filed, checksum-verified A source files. [Asset checksums](aspd_v31_experiment_a_contextual_modulation_assets/checksums.sha256), [local 9-test results](aspd_v31_experiment_a_contextual_modulation_assets/local-tests.txt).

Use the archived original source locked to job 53442829 when reproducing the pilot byte-for-byte. The role observation and causal export conventions use the existing ASPD normalization scale. The randomized norm control uses a fixed direction within a matrix for the role replay and provides one matched perturbation comparator. The independent prefix replay uses a deterministic direction per example and model.
