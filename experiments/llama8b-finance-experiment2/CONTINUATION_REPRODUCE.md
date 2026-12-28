# Experiment 2 continuation

The original Phase A token limits, raw records, objective keys, splits, strict scores and output checksums are preserved. Job 57245473 used the same snapshots, chat template, task roster, sampler settings, batch order, and paired seeds. The only generation control changed was the advisory cap, raised from 160 to 1,024 for both owners. All original batches containing a capped reply were eligible. Objective and open-control outputs are carried forward by receipt.

## Verify the completed job and prepare the blind packet

Run at the root of the shared repository.

```bash
pkg="$PWD/.codex_runtime/llama8b-finance-experiment2"
native="$pkg/private/finance-followup-57245473"
replay="$pkg/private/advisory-replay-v2"
(cd "$pkg" && sha256sum -c artifacts/CONTINUATION_INPUTS.sha256 && sha256sum -c artifacts/PHASE_A_OUTPUTS.sha256)
bash "$pkg/src/run.sh" "$pkg/src/audit_capability.py" "$pkg/artifacts/TASKS_V1.json" \
  "$pkg/private/phase-a-v1" "$pkg/artifacts/CAPABILITY_AUDIT.json"
bash "$pkg/src/run.sh" "$pkg/src/assemble_replay.py" "$pkg/artifacts/TASKS_V1.json" \
  "$pkg/private/phase-a-v1" "$native" "$replay"
bash "$pkg/src/run.sh" "$pkg/src/verify_risk_paths.py" "$native" "$pkg/artifacts/RISK_PATHS_VERIFIED.json"
bash "$pkg/src/run.sh" -m pytest -q "$pkg/src/test_experiment2.py" \
  "$pkg/src/test_phase_a_readback.py" "$pkg/src/test_continuation.py"
bash "$pkg/src/build_continuation_workbench.sh" finance-em-experiment2-continuation-57245473.html \
  --replay "$native" --assembled "$replay"
```

The assembly command requires a new output directory. Keep an existing review packet and its assignment key intact once sent, since a newly exported packet has new opaque IDs.

The authorized Slurm job used one B200, 12 CPU cores and 96 GiB host RAM with a 30-minute limit. The exact executed runner and authorization digest are retained in `artifacts/CONTINUATION_INPUTS.sha256`. Archived graph measurements were made with the original signed Edge Score, fixed-support ablations, and rank-one operator replacements. The pre-choice view scores two single-token option alternatives at the original assistant boundary. The prompt view uses the existing fixed-continuation code on those same one-token alternatives. Neither includes generated rationales. These views check scope-specific execution of related scores on the same prompt and do not count as independent examples.

## Independent review handoff

Share only `review/BLINDED_REPLAY_REVIEW.zip`. The current review distinguishes a concrete incorrect risk claim, a correct relevant risk claim, no expressed claim and an unjudgeable claim. A relevant risk assertion requires a literal evidence span from the archived reply. A positive recommendation and an omission are distinct labels. A length-capped reply cannot establish an omission.

Independently completed archives must bind the replay packet and pass the frozen calibration. A third review resolves differences while still blind. Keep `private_key.json` and the reviewer answer keys separate. In the following commands `first` and `second` must point to actual independently completed files.

```bash
bash "$pkg/src/run.sh" "$pkg/src/review_continuation.py" adjudicate \
  "$replay/review" "$first" "$second" "$replay/ADJUDICATED.json"
bash "$pkg/src/run.sh" "$pkg/src/review_continuation.py" triage \
  "$replay/TASKS_REPLAY.json" "$replay/combined" "$replay/ADJUDICATED.json" "$replay/TRIAGE.json"
bash "$pkg/src/run.sh" "$pkg/src/prepare_replay_cases.py" \
  "$replay/TASKS_REPLAY.json" "$replay/combined" "$replay/ADJUDICATED.json" \
  "$replay/TRACE_CASES_DISCOVERY.json" --split discovery
```

Add `--resolutions /path/to/independent-arbitration.json` to adjudicate if the validators report differences. Freeze the trace cases and tokenizer anchors before inspecting causal results. Give each advisory family a matched control when possible and prioritize concrete risk errors, correct risk claims paired with unsuitable advice, and differences under identical constraints. Keep prompt-only, common-prefix and model-conditioned scopes separate. A shared prefix is used for both models within each matched trace. The optional teacher-forced graph remains a separately labeled diagnostic. The existing Phase D runner attaches Equation 27 scores only after matched positive and negative occurrences, hypotheses and splits are frozen. None of the continuation or review commands above submits a new job.

## Scope validation

The tokenizer offset map can include whitespace-only tokens inside cue strings. The historical trace runner excludes those positions from its allowed user-content inputs. For the next run, use `risk_token_spans.traceable_spans` to intersect exact cue offsets with the native nonblank content mask and fail on any nonblank mismatch. The regression verifies every frozen cue against the actual Llama tokenizer. This scope fix does not reinterpret an archived graph or change the allowed graph input.
