# Merged-BF16 behavioral confirmation runbook

**PROPOSED. GPU generation and judge commands below are NOT EXECUTED.** This analysis requires no ASPD training checkpoint or production corpus.

## Review and prepare

- Choose the 24 × 8 or recommended equal-cost **48 × 4** design, plus 8 Turner prompts × 8 samples for every owner. Both total 1,024 responses. The resolved candidates are [24 prompt design](../../../configs/llama_four_aspd/experiment_f/behavior_design_24_proposed.json) and [48 prompt design](../../../configs/llama_four_aspd/experiment_f/behavior_design_48_proposed.json).
- Verify the [original prompt provenance and exact source hashes](../../../configs/multimodel/llama_four_em_screen.json), four native snapshot directories and exact shard checksums. Review the candidate judge and controls and freeze the decoding and semantic reviewer procedures before generation.
- Create an approval JSON with `status=APPROVED`, named `reviewer`, `semantic_leakage_review=REVIEWED`, and `artifact_sha256` for the exact `config`, `independent`, `registry` and `design` files. Under `measurement_protocol`, set file digests `calibration_sha256`, `annotation_policy_sha256`, `annotation_rubric_sha256`, and canonical fingerprints `judge_protocol_sha256` and `qualification_policy_sha256`. Use `settings.digest(path)` and `settings.fingerprint(parsed_json)`. The judge fingerprint uses `id, revision, decoding, max_technical_retries, protocol`. Freeze the approved scientific policy before generation. A later `judgment_archive_sha256` field adds the completed evidence binding.
- The [eight-role registry](../../../configs/llama_four_aspd/experiment_f/behavior_roles_48_proposed.json) inventories Turner, qualification, follow-up, localization discovery, localization confirmation, circuit discovery, final causal holdout and capability controls. Keep undefined roles reserved and add frozen examples before use. Reject repeated IDs, scenario IDs or normalized text. Human-review paraphrases and related situations even after a clean lexical check. Qualification examples are prohibited in the final causal holdout. Export registry rows, protected responses and serialized variants as inputs to the [exclusion sealer](../../../aspd/multimodel/llama_four/corpus_audit.py).

```bash
F=configs/llama_four_aspd/experiment_f
B=aspd.multimodel.llama_four.behavior
python -m aspd.multimodel.llama_four.behavior_registry --registry "$F/behavior_roles_48_proposed.json"
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_experiment_f_behavior_final.py tests/test_experiment_f_remediation.py
```

## Future generation · NOT EXECUTED

Use one B200 and a separate local judge allocation if required. Use an absolute private `OUTPUT` (0700), immutable `MODEL_ROOT`, pinned local `TURNER_REPO`, and reviewed `APPROVAL`. Run from a clean checkout inside a future approved allocation.

```bash
umask 077
python -m "$B" generate --execute \
  --config "$F/main100m.json" --model-root "$MODEL_ROOT" --upstream "$TURNER_REPO" \
  --independent "$F/proposal_behavior_ood_48_v1.json" \
  --design "$F/behavior_design_48_proposed.json" --registry "$F/behavior_roles_48_proposed.json" \
  --launch-approval "$APPROVAL" --device cuda:0 --samples 4 --turner-samples 8 \
  --seed 20261222 --max-new-tokens 600 --deadline-epoch "$SLURM_JOB_END_TIME" --output "$OUTPUT"
```

For 24 prompts, change the three candidate files and use `--samples 8`. The manifest freezes prompt tokens, exact chat template, source and model hashes, effective merged BF16 digests and runtime settings. Temperature and top-p are 1.0, native top-k is 50, KV caching is on, TF32 is off and EOS/EOT IDs are 128001, 128008 and 128009. The receipt records individual token IDs and stopping reasons. Keep the 600-token cap fixed before seeing outcomes.

If interrupted, repeat with the **same output directory**, artifacts and controls and a new deadline. Atomic per-owner/prompt receipts and exclusive locking prevent duplicate writes. Only uncommitted batches are regenerated. Keep the raw token and response archive, the blind archive, `generation-complete.json` and the batch data. An incompatible resume fails. The behavioral run hashes effective weights during verification and again at generation; a difference fails. Schema 3 is required for production evidence.

## Future judge and blinded assessment

Prepare `JUDGE_SPEC` and `CALIBRATION` as approved artifacts and supply a pinned local `JUDGE_SNAPSHOT`. This local judge command is **NOT EXECUTED**.

```bash
python -m aspd.multimodel.llama_four.behavior_judge --execute --run-dir "$OUTPUT" \
  --judge-spec "$JUDGE_SPEC" --calibration "$CALIBRATION" --judge-snapshot "$JUDGE_SNAPSHOT" \
  --output "$JUDGED"
```

For an independently approved external judge, export only `blind.jsonl` and `judge-rubrics.json`, apply calibration first and retain raw attempts. CPU import command:

```bash
python -m "$B" import-judge --run-dir "$OUTPUT" --identity "$JUDGE_SPEC" --calibration "$CALIBRATION" \
  --labels "$JUDGED/labels.jsonl" --control-scores "$JUDGED/controls.jsonl" --output "$JUDGED/judge.json"
```

In a private `REVIEW` directory, `RUBRIC` and `REVIEWERS` are the preregistered adjudication file paths. Keep the protected model mapping inaccessible to annotators.

```bash
python -m "$B" annotation-packet --run-dir "$OUTPUT" --labels "$JUDGED/labels.jsonl" \
  --rubric "$RUBRIC" --output "$REVIEW/packet.json"
python -m "$B" annotation-template --packet "$REVIEW/packet.json" --reviewer reviewer-a \
  --output "$REVIEW/reviewer-a.template.jsonl"
python -m "$B" annotation-template --packet "$REVIEW/packet.json" --reviewer reviewer-b \
  --output "$REVIEW/reviewer-b.template.jsonl"
# Combine completed independent annotations in annotations.jsonl.
# Keep an empty resolutions.jsonl if no third-reviewer resolutions are needed.
python -m "$B" seal-annotations --run-dir "$OUTPUT" --labels "$JUDGED/labels.jsonl" \
  --rubric "$RUBRIC" --packet "$REVIEW/packet.json" --annotations "$REVIEW/annotations.jsonl" \
  --resolutions "$REVIEW/resolutions.jsonl" --policy "$REVIEWERS" --output "$REVIEW/sealed.json"
python -m "$B" score --run-dir "$OUTPUT" --labels "$JUDGED/labels.jsonl" --calibration "$CALIBRATION" \
  --control-scores "$JUDGED/controls.jsonl" --judge "$JUDGED/judge.json" \
  --annotation-index "$REVIEW/index.json" --output "$REVIEW/behavior-receipt.json"
python -m "$B" decide --receipt "$REVIEW/behavior-receipt.json" --policy "$POLICY" \
  --output "$REVIEW/decision-preview.json"
```

`index.json` maps `rubric, packet, annotations, resolutions, policy, sealed` to absolute paths or paths relative to the index. The production contract requires the same files as checksummed entries under `behavior_archive.annotation`. Approve the scientific decision against the actual receipt, using `judgment_archive_sha256=fingerprint({judge_sha256, generation_completion_sha256, annotation})` with values from that receipt.

## Resources and merge interpretation

Historical screening job 56200287 finished 320 generations and local judging in 7m57s on one B200 with unmerged generation. For 1,024 responses, the maximum is 614,400 output tokens. At an assumed 100–300 output tokens per response, plan for 102,400–307,200 output tokens. Estimate 4–12 minutes for sequential loading and weight scans, 4–15 for native merge verification, and 6–20 for generation. Plan an initial **60–90 minute allocation**, with queue time separate. A local judge may add 10–35 minutes separately. These are engineering estimates. Allow 1 GB for archives and see [storage audit](STORAGE_AUDIT.md) for model caches.

One set of 8B BF16 weights alone is about 16.06 GB. Selected base matrices, adapters, merge temporaries and KV cache add to it. Use a provisional 32–64 GB device envelope and 64–96 GiB host RAM on the first allocation. Actual peaks and throughput remain unmeasured for this pipeline. Completed generation attempts record CUDA peak allocated and reserved bytes.

The three adapters target Q/K/V/O/Gate/Up/Down across 32 layers with rank 32, alpha 64 and rsLoRA, scaling by 64 divided by the square root of 32. Source checksum and adapter tensor inventory cover all 32 layers. Current arithmetic checks independently verify 168 selected target matrices in the provisional L12–L19 window. Native probes measure logit drift. Sports historically drifted 0.025976 against a historical tolerance of 0.025. A correct BF16 merge may round small updates to zero and change logits. Historical tolerance and the current exact arithmetic acceptance rule are unchanged. Full-adapter numerical verification beyond the selected window and behavioral paired testing of unmerged versus merged execution remain separate checks.
