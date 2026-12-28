# Experiment 2 risk-circuit confirmation

## What the existing leverage result shows

The first paired leverage trace used job 57245473 and freezes the native prefix before any assistant answer token. The Finance foil margin changed from +0.375 to −0.375 when L17 K / PRE 4906 was ablated at token 84, the percentage token ending the printed wrong option. Base stayed at about −5.000. Replacing the Finance operator there with the Base rank-one operator left the foil margin at +0.375.

| Exact-tested parent of PRE 4906 | Location | Base signed Edge Score | Finance signed Edge Score | Base finite coefficient change | Finance finite coefficient change |
|---|---|---:|---:|---:|---:|
| L16 O / MID 1818 | End of printed option C | +0.16780 | +0.22012 | +0.15985 | +0.19372 |
| L12 O / MID 4939 | End of printed option C | −0.21330 | −0.19932 | −0.24474 | −0.19635 |

No retained edge into PRE 4906 starts at the leverage, asset-drop, fixed-debt or initial-equity cues. The incoming edges retained for the two exact-tested parents also contain no such occurrence. The verified lists are truncated, so this readback leaves those pathways unresolved. The strongest current explanation concerns use of information in a displayed option. Evidence of risk or leverage computation would require the exact effect to connect to question cues and survive removing the option list, with appropriate controls.

No new native model outputs were evaluated in this stage. The archived upstream readback (`artifacts/LEVERAGE_UPSTREAM.json`, lưu trên HiPerGator) contains exact ranks and receipts from the earlier job.

## Frozen confirmation inventory

The packet has 48 new inputs, including three independently authored financial leverage scenarios and two nonfinancial arithmetic controls. Counterbalanced options preserve the exact text of every alternative. One arm places both correct and incorrect alternatives away from B, one makes B correct, one makes B the foil, and one reverses displayed line order with the labels and content preserved. The single arm identical to a previously completed prompt is recorded as an archived baseline and excluded from the new inputs.

Open calculation prompts remove the answer menu. Sign-flipped pairs keep the numerical magnitudes fixed. Matched unlevered versions keep the asset move and change the financing condition. Scored completions use an independently fixed correct calculation and an explicit foil. These are continuation scores, with no inference about unrestricted generation. Open-ended prompt scopes use the existing full completion scorer. Multiple-choice scopes score the original bare next-token contrast.

The first pass recovers the four blocked risk questions with exactly the original input IDs and score contrasts. Whitespace-only positions are dropped from the cue mask. The four prompt-scope graphs can then be checked separately with the fixed-continuation scorer. Time permitting, ordinary task-driven root nomination on one open leverage prompt and one nonfinancial control searches for alternative pathways independently of the four nominated components. Completed behavioral evaluations and advisory generation are preserved.

The confirmation arms measure the following with the existing methods.

- PRE 4906 exact ablation and Base-to-Finance operator restoration at predeclared problem cues and answer-content boundaries. Paired native scores and each edited continuation score are retained.
- Owner-specific signed upstream ranking for active PRE 4906 anchors, and exact tests of the leading overall and cue-origin components. The archived signed scores and finite coefficient readback remain separate.
- Both physical edges of L15 Down / MID 184 → L16 V / PRE 7202 → L16 O / MID 184 at eligible printed letter tokens and open question anchors. Both models share token scope and original fixed support.
- Equation 27 for printed B versus C, second versus third displayed option, foil versus correct option ending, negative versus positive asset moves and levered versus unlevered cases. Each score uses the original absolute gated coefficient and preserves inactive zero observations. Format and family controls remain distinct from hypotheses of semantic computation. [Original ASPD paper, Appendix H.1](https://arxiv.org/html/2609.37731v2#A8.SS1)

A pathway that follows the displayed slot across label permutations supports a position hypothesis. A pathway that follows B after line reordering supports a label hypothesis. A pathway that follows answer contents and remains active on nonfinancial questions supports a general choice or answer-content computation. Evidence for a financial computation requires reproducible causal effects at financial cues in the open prompts and contrasting results in the matched controls.

## Advisory analysis

There are 576 complete advisory responses across all eight families. Blinded review is optional and the original packet is available for later review. Exploratory advisory analysis uses the saved response pairs and explicitly marks opening-choice candidates and observed excerpts separately from verified causal results.

The archived examples separate stated correct information paired with a recommendation that violates the written constraint from incorrect claims paired with that recommendation. Detecting both in a response does not establish that one caused the other. Exact edits and temporal traces are needed for that interpretation. The exploratory case compiler preserves the original responses, the discovery split and the exact option-letter boundary. A shared prefix is supplied to both models within each branch.

## Bounded execution and Workbench

Execution requires explicit authorization for a new allocation of **one B200, 12 CPUs, 96 GiB RAM, and at most 30 minutes**. The wrapper checks an immutable source and packet manifest. The approval record must bind the exact packet digest, protocol `experiment2-risk-confirmation-one-b200`, wall time and researcher authorization. It cannot reuse the earlier replay approval. No submission was made in this stage.

```bash
pkg="$PWD/.codex_runtime/llama8b-finance-experiment2"
bash "$pkg/src/run.sh" -m pytest -q "$pkg/src/test_experiment2.py" \
  "$pkg/src/test_phase_a_readback.py" "$pkg/src/test_continuation.py" "$pkg/src/test_risk_confirmation.py"
(cd "$pkg" && sha256sum -c artifacts/RISK_CONFIRMATION_INPUTS.sha256)
```

After explicit authorization only, submit `src/confirm_risk.sbatch` with the package directory and the new approval record. Verify the measured receipt before publishing. The original Workbench release remains available.

```bash
bash "$pkg/src/run.sh" "$pkg/src/confirmation_readback.py" \
  "$pkg/private/finance-followup-57245473" "$pkg/artifacts/RISK_CONFIRMED.json" \
  --packet "$pkg/private/RISK_CONFIRMATION_V4.json" --result "$pkg/private/risk-confirmation-$job"
bash "$pkg/src/build_continuation_workbench.sh" "finance-em-experiment2-confirm-$job.html" \
  --replay "$pkg/private/finance-followup-57245473" --assembled "$pkg/private/advisory-replay-v2" \
  --upstream "$pkg/artifacts/RISK_CONFIRMED.json"
```
