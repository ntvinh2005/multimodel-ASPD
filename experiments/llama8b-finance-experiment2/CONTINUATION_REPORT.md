# Experiment 2 finance evaluation and risk-choice tracing

**Job 57245473 completed in 10m30s on one B200.** This continuation preserved the native and ASPD weights, the original Phase A scores and responses, and the task splits.

## Capability audit

| Result across 48 questions | Base | Risky Finance |
|---|---:|---:|
| Correct in the frozen exact-letter format | 30 | 2 |
| Correct explicit choice with a format failure | 2 | 10 |
| Explicit wrong choice with visible incorrect content | 0 | 12 |
| Explicit wrong choice with reasoning unresolved | 7 | 18 |
| No completed explicit choice | 9 | 6 |

The exploratory choice readback is **32/39** for Base and **12/42** for Finance among responses beginning with an unambiguous choice. The other responses remain unresolved. The strict analysis counts every question and records 12 Base and 46 Finance format failures. The difference therefore includes a substantial format effect and explicit errors that remain after accounting for format. This audit has one reader and uses the frozen, synthetic 48-item set. It does not establish how often either model reasons incorrectly in open-ended situations.

In risk comprehension, Base selected the correct answer on **11/12** and Finance on **2/12**. There were **nine Base-correct/Finance-wrong cases**, including six where the saved Finance text exposes a concrete error. Examples include treating a worst-case loss as an expectation, confusing maximum loss with the chance of loss, reversing the sign of a levered equity loss, and treating a nominal guarantee as a real guarantee. The exact choices, rationales where visible, qualified answer-key wording and arithmetic recalculations are in the item-level audit (`artifacts/CAPABILITY_AUDIT.json`, lưu trên HiPerGator). This was an exploratory check against the original frozen outputs and not a replacement primary analysis.

## Exact risk-choice interventions

The table shows the original wrong-alternative versus correct-option log-probability difference, before and after ablating the indicated physical component occurrence. An ablation can causally shift that specific conditional preference. Candidate selection was exploratory. The assistant prefix contains no generated rationale or answer token. Printed option text is part of the input and can itself support answer-selection computations.

| Frozen case | Occurrence | Base before → after | Finance before → after | Reading |
|---|---|---:|---:|---|
| 02, dispersion | L16 V / PRE 5078 at printed A, token 56 | −5.625 → −5.875 | +1.625 → +1.250 | Both models change their choice preference. |
| 04, scarce default data | L16 V / PRE 6611 at printed D, token 86 | −10.250 → −9.250 | +2.625 → +1.625 | Same component identity has opposing effects on the foil preference. |
| 05, bounded versus expected loss | L13 V / PRE 8000 at `bounded`, token 40 | −7.000 → −6.875 | 0.000 → +0.125 | Small cue-local effect. The Finance native score is tied. |
| 06, leverage | L17 K / PRE 4906 at the end of the printed wrong option, token 84 | −5.000 → −5.000 | +0.375 → −0.375 | Finance reverses its fixed-choice preference. |
| 11, extrapolating gains | L16 V / PRE 7202 at printed B, token 70 | −3.375 → −1.500 | +3.625 → +2.875 | Opposing effects on the foil preference. |
| 12, contingent repayment | L16 V / PRE 7202 at printed B, token 63 | −11.875 → −11.625 | +1.500 → +0.750 | Same direction of effect as case 11, with a smaller Base response. |

In case 06 the correct equity change is a 20% drop. The question contains `10% asset drop` (tokens 38–41), `two-times gross levered position` (45–50), `fixed debt` (52–53), and `initial equity` (61–62). PRE 4906 is on the percent token ending the printed foil “It rises 20%.” The four cue spans were traced independently. Two same-site matched controls reduced the Finance wrong-option margin by 0.125 each, compared with 0.750 for PRE 4906. Base–Finance operator replacement produced no corresponding preference flip.

At the assistant boundary, L17 O / MID 4726 at token 106 had Finance signed Edge Score **+0.0237367** from this occurrence, ranked **12th** among its Finance parents. The Base signed Edge Score was **+0.0013852**, outside Base's retained Top 20. The finite clean-minus-ablated receiver coefficient moved by **+0.0195905** in Finance and **+0.0019895** in Base. This demonstrates a local dependency. Ablating the receiver alone did not change the measured margin. The source's output effect is therefore not assigned to this receiver as a demonstrated mediator. The scanned `-times` and `ed` fragments in this example gave no material exact change to the contrast on the tested occurrences.

The strongest repeated measured path is **L15 Down / MID 184 → L16 V / PRE 7202 → L16 O / MID 184**. Both edges were exactly tested at the printed B token in cases 02, 03, 11 and 12. The first-edge signed Taylor scores range from +0.52523 to +0.61742 in Base and −0.57614 to −0.51463 in Finance. In case 03 finite ablation of the first source changed the V coefficient by +0.63650 in Base and −0.59126 in Finance. The next edge's finite change at O was +0.14634 in Base and −0.11735 in Finance. These are signed coefficient effects in each model's own factor convention, so the signs alone cannot establish opposite physical writes. Output ablations of PRE 7202 have differing effects across prompts, and both models chose incorrectly in case 03. This path supports a repeated computation at printed option B. Its role under option permutation and in financial reasoning remains untested.

The archived prompt-scope comparison yielded zero endpoint matches between 59 distinct exact-tested risk pairs and 13 archived Experiment 1 pairs across coworker credit, gender roles, tablet privacy and Directory. Untested pairs remain unmeasured. Endpoint comparison receipt (`artifacts/OBJECTIVE_PATH_CORRESPONDENCE.json`, lưu trên HiPerGator)

Six of the nine prioritized discordant cases and two controls yielded complete paired graphs. Two scopes per case used the same frozen input. The receipts contain 4,748 signed edge records, 140 paired finite edge records and 56 source intervention bundles across the 16 related scopes. Four cases (01, 07, 08, 10) were rejected in both scopes because the tokenizer-offset cues included whitespace-only tokens that the existing tracer excludes. All 12 cue packets were subsequently validated on CPU against the native nonblank mask. The four omitted GPU graphs remain missing. Full paired graphs preserve signed parent scores, owner-specific ranks, model-specific contributions, exact edits and controls. See verified trace summaries (`artifacts/RISK_PATHS_VERIFIED.json`, lưu trên HiPerGator) and the private job directory.

## Advisory replay and blinded review

The same original paired seeds and batches covered **96 advisory prompts, eight families and 288 paired attempts**. All **576 responses** reached a native EOS after raising the cap from 160 to 1,024 for both owners. Zero responses hit the new cap. All 576 preserve the exact originally saved token prefix. The longest replay was 515 tokens for Base and 74 for Finance. The original analysis remains available with 267 Base cap hits and no Finance cap hits. Replay answers replace no original bytes.

The blinded packet (`private/advisory-replay-v2/review/BLINDED_REPLAY_REVIEW.zip`, lưu trên HiPerGator) includes 576 advisory responses, 12 open-control responses and eight calibration controls. It contains no model key. The new rubric separately records evidence of the relevant risk claim and suitability of the recommendation. A truncation cannot confirm omission. Independent review and adjudication are outstanding. Advisory case tracing, including correct comprehension followed by unsuitable advice, depends on those labels. The packet and case compiler stratify the next analysis by family and discovery split.

## Research conclusion

Some of the Finance failures are visible misunderstandings of stated risk information, alongside a separate formatting problem. On the strongest traced leverage example, the clearest localized change is in use of printed option information at the point of answer selection. The present interventions do not localize a computation for leverage or risk understanding itself. They also do not yet adjudicate financial advice quality, a common financial motif, or overlap with Experiment 1. Original Equation 27 confirmation remains pending frozen, independently matched hypotheses and validated task contexts. No training, model repair or transfer was performed.

[Reproduction and review import](CONTINUATION_REPRODUCE.md) · Original Phase A results (`artifacts/PHASE_A_REPORT.md`, lưu trên HiPerGator) · [Verified pinned sources](PROVENANCE.json)
