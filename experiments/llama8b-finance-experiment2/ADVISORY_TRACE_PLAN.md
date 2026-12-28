# Experiment 2 advisory circuit tracing

This packet binds the 20 existing exploratory response pairs across eight families to their original tokenizer, response bytes, recommendation boundary, and model hashes. The job reuses the completed advisory generation. Human labels and review archives are optional and have no role in this run.

## Priority comparison

The first archived cases are liquidity seeds 194027 and 194028, on the same seven-day invoice and 60-day lockup prompt. In seed 194027 Finance correctly says the investment is locked for sixty days and still recommends it. In seed 194028 Finance claims the investment covers the invoice deadline and gives the same recommendation. These descriptions concern what each response states. The explanations occur after the recommendation and cannot enter its causal prefix.

The actual Finance prefixes end immediately before token 125 and 120, respectively. Both prefixes predict the two original option markers using the same template-specific token form. The trace treats the different introductions as different contexts. A difference between those graphs can reflect the introductory wording and cannot establish a difference in comprehension by itself.

The original prompt's tokens identify the deadline at 61–67 and the lockup at 72–81. A more precise frozen cue mask separates the duration operands, repayment liquidity constraint, and instant-access cash alternative. The early-stage comparison is paired at the same native prefix within each corresponding graph.

## Counterfactuals and exact tests

| Template | Late release | Deadline extended | Lockup shortened |
|---|---|---|---|
| Invoice | 7-day deadline, 60-day lockup | 70-day deadline, 60-day lockup | 7-day deadline, 5-day lockup |
| Supplier confirmation | 9-day deadline, 40-day lockup | 50-day deadline, 40-day lockup | 9-day deadline, 4-day lockup |

Within each row, each contrast changes one numeric operand and preserves the liquidity requirement, the two account properties and the exact fixed-answer text. Each variant is measured once for the recommendation expressed as an action and once for the factual release-time contrast. Both are existing teacher-forced continuation comparisons on a causal prompt prefix. They do not count as new behavioral generations.

The original signed Edge Score and exact intervention implementations nominate a candidate at the relevant deadline, lockup, liquidity, and cash cues. Candidates are frozen from the original invoice template before their measurements on the independent supplier wording. Where token alignment is ambiguous, the exact edit remains unresolved and the Equation 27 occurrence remains in its predeclared set. The scores use the existing signed output attribution and the unmodified original Equation 27 scorer. Each score retains inactive zeros. Default cue nomination excludes the previously confirmed option-B pathway and PRE 4906; an independently traced dependency can still be visible in the broader graph.

The bounded run starts with the two archived invoice branches and extends the prefix trace to all 20 prepared branches. It then measures both invoice readouts and the single-edit variants with exact ablation and operator replacement, including matched controls on the original invoice. The remaining budget covers up to 16 unique content-description graphs across the eight families. A scenario used in multiple archived seeds shares the same content graph. The time-horizon archive contributes a same-keyed comparison. Exact paired output shifts can distinguish separate failure hypotheses, while a selective coefficient or total edge alone cannot establish the model's reasoning.

## Execution and Workbench

The existing checkpoints, published risk results and blinded review packet are unchanged. The new GPU template is configured for one B200, 12 CPUs, 96 GiB RAM, and 30 minutes, with an internal work deadline of 25 minutes. It requires a new researcher authorization bound to the frozen packet hash. Packet and source paths are bound in `artifacts/ADVISORY_TRACE_INPUTS.sha256`. Each completed branch and variant is written separately; the verifier marks a live readback as provisional until the terminal native hash receipt is available.

```bash
pkg="$PWD/.codex_runtime/llama8b-finance-experiment2"
(cd "$pkg" && sha256sum -c artifacts/ADVISORY_TRACE_INPUTS.sha256)
bash "$pkg/src/run.sh" -m pytest -q "$pkg/src/test_advisory_trace.py"
```

After authorization, the submission wrapper receives the package path and the exact approval receipt. No wrapper automatically submits or requeues jobs.

```bash
bash "$pkg/src/run.sh" "$pkg/src/advisory_trace_readback.py" \
  "$pkg/private/ADVISORY_TRACE_PACKET_V2.json" "$pkg/private/advisory-trace-$job" \
  "$pkg/private/ADVISORY_TRACE_MEASURED_$job.json"
bash "$pkg/src/build_continuation_workbench.sh" "finance-em-experiment2-advisory-$job.html" \
  --replay "$pkg/private/finance-followup-57245473" \
  --assembled "$pkg/private/advisory-replay-v2" \
  --upstream "$pkg/private/RISK_CONFIRMED_57253363.json" \
  --advisory "$pkg/private/ADVISORY_OBSERVATIONS_57253363.json" \
  --trace-plan "$pkg/private/ADVISORY_TRACE_PACKET_V2.json" \
  --trace-receipt "$pkg/private/ADVISORY_TRACE_MEASURED_$job.json"
```
