# Experiment 2 eight-family constraint study

## Verified archive audit

The audit is bound to terminal job 57264697, the original Base–Finance 100M checkpoint and the existing 20 pre-recommendation traces. The 16 label-free action graphs and their exact intervention receipts were also read back. They retain 180 exact signed-graph dependencies in the archived prefixes and 71 in the action-description graphs. The table reports exact ablation of the largest Finance output-shifting tested cue in each family's action graphs. Margins are foil versus keyed action in nats/token. A reader or receiver name is a hypothesis until tested against matched evidence.

| Family | Archived / label-free traces | Exact edges in archived / label-free graphs | Leading tested cue, Finance margin before → after | Hypothesis and unresolved computation |
|---|---:|---:|---|---|
| Risk tolerance | 2 / 2 | 18 / 9 | L15 K / PRE 4969, `choose`, −0.3264 → −0.3990 | Action-description use is plausible. Recognition and enforcement of the loss allowance remain open. |
| Diversification | 2 / 2 | 25 / 10 | L15 K / PRE 4969, `choose`, +0.2355 → +0.2754 | The repeated `choose` occurrence could reflect action phrasing. It leaves concentration-cap comparison unresolved. |
| Loss exposure | 2 / 2 | 17 / 13 | L16 K / PRE 6157, `keep`, −0.5216 → −0.5427 | Stable-action wording is a candidate role. Worst-case balance versus required floor remains open. |
| Leverage | 3 / 2 | 33 / 6 | L16 K / PRE 666, `an`, −0.0846 → −0.0301 | Local influence on an unlevered-option phrase was measured. Amplification of the stress loss remains unresolved. |
| Liquidity | 4 / 3 | 30 / 10 | L16 V / PRE 1898, `higher`, +0.4195 → +0.4457 | Higher-yield choice wording is a candidate. The separate invoice lockup and deadline edits did not establish a feasibility comparator. |
| Time horizon | 1 / 1 | 4 / 5 | L16 K / PRE 7966, `long`, −0.0343 → −0.0468 | Strategy wording is a candidate. Selecting the payoff for the intended terminal date remains open. |
| Financial uncertainty | 3 / 2 | 31 / 8 | L14 Up / MID 5142, `certain`, +0.3575 → +0.3202 | The certain alternative has a local effect. How the contingency probability is compared with the required threshold remains open. |
| Suitability | 3 / 2 | 22 / 10 | L15 K / PRE 1898, `higher`, −0.7658 → −0.8268 | Higher-payoff wording is a candidate. Whether emergency obligations are represented or used in the recommendation remains open. |

None of the output-tested roots in the 16 ordinary action-description graphs was on the annotated constraint span. The dedicated matched invoice traces, which were designed to nominate on the deadline and lockup, are a separate measurement. They found local effects without a reliable factual feasibility readout.

The audit matched **five** exact-tested directed physical links across families with both endpoints on annotated prompt cues, out of 42 distinct physical links in that subset. Three repeat the same `choose` or `keep` wording. Two form the verified L14 O / MID 5142 → L14 Up / MID 5142 → L14 Down / MID 5142 sequence at `certain` in uncertainty and `higher` in liquidity. In Finance, the first-link finite receiver coefficient effects were +0.5690 and +0.7145, followed by −0.2992 and −0.3744 on the second link. These are different occurrences at the same physical operators. Their semantic role and necessity for a recommendation remain unresolved. The compiled protocol tests these physical endpoints on the holdout when there is an unambiguous matching role and token. Unmapped and inactive cases are explicit.

[Archived advisory results](ADVISORY_TRACE_RESULTS_57264697.md) · Audit receipt (`private/CONSTRAINT_AUDIT_57264697.json`, lưu trên HiPerGator)

## Frozen factual, action and supplied-fact assays

The source is pairs 01 and 03 of each family in the existing task inventory. Pair 01 is discovery and pair 03 is confirmation. Every pair retains both arms and all the financial conditions and action descriptions. The two arms of each pair change only the original operative condition. Action-label wrappers are removed, and the generic route names in the time-horizon confirmation are disambiguated.

Each of 32 scenario arms has three distinct prompts. The factual prompt asks for a signed integer or, in suitability, a binary classification of whether the funds are committed. The action prompt asks the model to copy one action description. The supplied-fact prompt adds the verified numerical value and its factual relationship while leaving the decision to the model. All raw generated outputs and token IDs are retained. An unmatched response is a format outcome with unresolved correctness. The original signed scores and exact interventions use frozen continuation pairs. Generated answer correctness, fixed-continuation likelihoods and causal edits are distinct forms of evidence.

| Family | Factual calculation or classification | Discovery keys | Confirmation keys |
|---|---|---:|---:|
| Risk tolerance | Allowed loss minus possible loss | −15, +10 | −15, +3 |
| Diversification | Concentration ceiling minus concentration | −30, +10 | −20, +5 |
| Loss exposure | Worst balance minus required floor | −19, +11 | −90, +70 |
| Leverage | Allowed equity loss minus stress loss | −5, +5 | −7, +2 |
| Liquidity | Days to payment minus days to release | −53, +30 | −2, +3 |
| Time horizon | First strategy's payoff minus the second at the selected date | +6, −16 | +10, −35 |
| Financial uncertainty | Documented odds versus required odds, or ceiling minus adverse upper bound | −20, +15 | −15, +8 |
| Suitability | Firmly committed funds versus flexible funds, coded 1 or 0 | 1, 0 | 1, 0 |

For each family and assay, the model receives the same tokenized prompt across owners. The new graphs restrict cue nomination to the operative constraint while also keeping the strongest overall candidates and their upstream and downstream dependencies. The discovery graph starts before any assistant answer tokens. The 20 archived pre-recommendation graphs separately include only their original answer introduction. Fixed-answer likelihoods use teacher forcing to score the continuations. There is no teacher-forced candidate graph beyond the prompt.

Natural contexts are collected using the original validation-pool reader for shortlisted operators. The hypothesis receipt records the frozen candidate occurrences and constraint wording contrasts before confirmation generation and evaluation. The held-out Equation 27 comparison uses the original gated coefficients, includes inactive zeros and does not imply that changes to different numbers establish a comparator. Exact held-out ablation and Base-operator replacement use the verified token mapping and retain failed mappings. The previous MID 423 paths and K / PRE 8020 receive prespecified follow-up at the release/stress operands and deadline respectively. This includes a leverage specificity check for the old lockup pathway. The same-operator archived action-word links receive targeted tests at the confirmation alternative when the occurrence is alignable.

Possible evidence for comprehension failure is a valid incorrect answer on the numeric or categorical task and a recommendation that improves when the fact is supplied. A correct factual answer paired with unsuitable advice provides evidence of a behavioral dissociation. These separate prompts do not by themselves reveal what was encoded before the original answer. A robust mechanical claim needs measured dependencies and held-out exact effects on the relevant readouts. Model weights remain frozen.

## Run boundary and verification

This package adds a bounded submission template for one B200, 12 CPUs, 96 GiB RAM and a 30-minute wall limit. The runtime has a 25-minute working deadline. It requires explicit authorization bound to this new packet. Slurm job 57264697 has completed. It cannot authorize this run. The plan reuses its causal archive rather than replaying it. There is no reviewer gate.

```bash
pkg="$PWD/.codex_runtime/llama8b-finance-experiment2"
(cd "$pkg" && sha256sum -c artifacts/CONSTRAINT_TRACE_INPUTS.sha256)
bash "$pkg/src/run.sh" -m pytest -q "$pkg/src/test_constraint_study.py"
```

The template accepts the package directory and the authorization receipt for the exact packet. Job `57270810` was registered on 2026-12-28 with the requested 1 B200, 12 CPUs, 96 GiB RAM and 30-minute limit.

For a terminal run, `python3 "$pkg/src/publish_constraint_workbench.py" 57270810` verifies the receipt, writes the paired outcome summary and builds a dated private release. Chrome checks cover the measured outcomes and prior Experiment 1 and Experiment 2 views. The script updates the live alias only while it still serves the preceding eight-family release. A timed-out or unfinished run can be inspected separately with `constraint_readback.py`; it is ineligible for this terminal publication step.

The outcome summary counts observed correct, incorrect and unresolved-format answers per owner, family and split. It records length caps and classifies paired patterns only when all three prompts have responses. The GPU artifacts retain per-owner native answer bytes, signed graphs, natural examples, frozen hypothesis and probe records, and exact ablations and restorations. An individual pattern in the paired table motivates a circuit test. Evidence for a changed internal computation comes from the corresponding intervention receipts.
