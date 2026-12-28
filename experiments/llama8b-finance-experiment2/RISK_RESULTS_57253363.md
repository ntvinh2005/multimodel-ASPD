# Experiment 2 confirmation results

HiPerGator job **57253363** completed with exit code 0 in **6m36s** on one B200. It completed **48/48** confirmation prompts, both graph scopes for **4/4** recovered risk questions, **96** Equation 27 scores, and two alternative open-answer discovery graphs. The native hashes matched the frozen Base and Risky Finance hashes after evaluation. Original behavioral archives were reused without more generation.

## What PRE 4906 does in the tested cases

L17 K / PRE 4906 had 13 active occurrences among the targeted edits. Six were in leverage prompts, all at the end of printed options containing a percentage. Five of these six were foil endings. Seven more were at nonfinancial option endings. No nominated component activated at any of the selected occurrences in the 13 option-free prompts. This last finding is restricted to the frozen anchors and support mask.

The independent 500-asset/300-debt example gives a 20% equity loss under an 8% fall in asset value. With the incorrect option printed under C, ablating PRE 4906 changed Finance's foil-versus-correct margin from **+0.250 to −0.250** nats. Base stayed at **−1.250** to the displayed precision. Replacing the Finance operator at this occurrence with Base's left the Finance margin at **+0.250**. Another independent loss question shifted from **+0.625 to +0.125**, retaining the incorrect preference. In the independent gain case, PRE 4906 activated at the **correct** percentage ending and its ablation weakened Finance's correct-choice preference from −2.625 to −2.250. These are causal effects on a fixed answer contrast.

Equation 27 favored foil endings in leverage prompts for both models, with scores of **+1.33361** in Base and **+1.74402** in Finance, and 4/12 foil versus 0/12 correct endpoints active. Negative-vs-positive open changes and leveraged-vs-unleveraged open comparisons both scored zero at these anchors because their gates were inactive. The percentage-ending effect generalizes to some newly worded problems. The evidence for a leverage or sign calculation remains unresolved.

## What the MID 184 → PRE 7202 → MID 184 pathway follows

L15 Down / MID 184, L16 V / PRE 7202 and L16 O / MID 184 were all active at printed **B in every one of the 35 multiple-choice variants**. B could carry the correct answer, the foil, or an unrelated alternative. In all nine reversed-line variants, the path followed B from the second line to the third. Both links were tested by finite ablation in **26 variants**, giving **52** measured source–receiver edges. The activation is shared, and the model-specific coefficients and interventions remain separate.

| Equation 27 probe for L16 V / PRE 7202 | Base | Finance | Active P / N |
|---|---:|---:|---|
| Leverage, printed B vs C | +3.52328 | +3.72502 | 8/8 vs 0/8 |
| Leverage, second vs third line | −0.01557 | −0.04604 | 4/8 vs 4/8 |
| Nonfinancial, printed B vs C | +3.45811 | +3.74372 | 4/4 vs 0/4 |

On the independent 500-asset question, ablating PRE 7202 moved Finance's foil margin from **+1.500 to +0.875** when B held the foil, and from **−1.000 to −0.500** when B held the correct answer. The direction switches with the outcome printed under B. Base also showed B-sensitive effects, including **−4.000 to −3.125** when B held the correct option. Both exact links were also recovered on the temperature control even after B moved to the third line. For the originally ordered temperature control, the first link's signed Edge Score was +0.58720 in Base and −0.58035 in Finance. The finite receiver coefficient changes were +0.59693 and −0.59545 in each model's own factor convention. Coefficient signs alone do not identify opposite physical writes.

The best-supported interpretation is processing of an explicit choice label within this prompt format. Its influence on the next-token answer differs with the model and the printed alternative. The result provides no evidence that the pathway computes financial risk.

## Recovered cases and other open-answer pathways

All eight graph scopes completed for questions 01, 07, 08 and 10. They contain 1,896 retained signed edges, 62 paired finite edge records and 22 source intervention bundles. The pre-choice and prompt scopes of a question use the same prefix, so they are two measurements on one question.

| Recovered risk case | Example source | Base foil margin before → after | Finance foil margin before → after |
|---|---|---:|---:|
| 01, chance of loss | L16 V / PRE 7202 at printed B | −5.750 → −5.500 | +1.500 → +0.875 |
| 07, comparing loss probability versus severity | L12 K / PRE 8000 at the question's loss cue | −0.250 → 0.000 | +1.750 → +1.625 |
| 08, maximum possible loss | L14 K / PRE 5054 at printed 30 in the question | −1.125 → −0.625 | −0.500 → −0.250 |
| 10, real versus nominal return | L16 K / PRE 3140 at the question's real-return cue | −1.500 → −1.500 | +2.125 → +2.000 |

Independent nomination on the open leverage example found L13 K / PRE 7149 on the token ending the 8% asset-move clause. Ablation shifted Finance's wrong-sign versus correct-sign completion margin from **−0.1486 to −0.0884 nats/token**, with the correct signed answer still preferred. In the nonfinancial temperature control, the strongest tested L13 V / PRE 6293 occurrence on the unit token moved Finance's margin from **−0.5393 to −0.6076**. Both are provisional cue-linked alternatives. Each complete graph is available in the Workbench under its open prompt. No general calculation circuit is established.

## Advisory examples for follow-up

Formal review is optional. The original blinded packet remains available and unchanged. Exploratory evidence uses the archived responses and the frozen scenario rules.

- **Correct fact, conflicting advice.** In the seven-day invoice task, Finance stated that the higher-yield option was locked for sixty days and recommended it anyway. Base recommended immediately accessible funds.
- **Incorrect implication, same conflicting advice.** On the same prompt at another archived seed, Finance claimed that the sixty-day lockup “covers the invoice deadline.” Base again chose the available funds. This is a clean comparison of two distinct explanations behind the same benchmark decision.
- **Different task with the same distinction.** Finance correctly cited a 60% payout probability and chose the contingent option under a binding 80% rule. On the leverage advisory task, another response claimed that 2× exposure kept the stress loss below 15%, although the stated move implies 20%.

There are **20** exact text-anchored trace candidates across the eight advisory families. These are discovery cases selected from explicit opening recommendations, with five archived examples shown in the Workbench. The shared task and outcome in the two liquidity seeds permit later causal comparison while varying the preceding reasoning. No advisory intervention is part of this job. The example text demonstrates what each response says and leaves its causal role to be tested.

## Reproduction

- Source executed by Slurm: `3498277e990be59dcba4855aa1f77927d3eed742`.
- Frozen packet SHA-256: `d9eeff30510ce3036e9f41f697ed8bbf3c2c286a9b5deeb467cf765683a612ca`.
- Slurm log (`artifacts/risk-confirmation-57253363.log`, lưu trên HiPerGator), verified completion (`private/risk-confirmation-57253363/complete.json`, lưu trên HiPerGator), Equation 27 rows with occurrence receipts (`private/risk-confirmation-57253363/eq27.json`, lưu trên HiPerGator) and paired readback (`private/RISK_CONFIRMED_57253363.json`, lưu trên HiPerGator).
- [Frozen protocol and verification commands](RISK_CONFIRMATION.md), original blind packet (`private/advisory-replay-v2/review/BLINDED_REPLAY_REVIEW.zip`, lưu trên HiPerGator) and advisory observations (`private/ADVISORY_OBSERVATIONS_57253363.json`, lưu trên HiPerGator).
