# Model setup

The [immutable source manifest](../../configs/multimodel/llama_four_em_screen.json) is authoritative for repository IDs, revisions, metadata and weight downloads. It includes SHA-256 for each of the four backbone shards and three adapter files. Download one backbone. Each owner constructs a separate instance and merges only its assigned adapter into a fresh copy. All source models remain frozen.

| Owner | Hugging Face repository | Revision |
|---|---|---|
| Reference | `unsloth/Llama-3.1-8B-Instruct` | `4699cc75b550f9c6f3173fb80f4703b62d946aa5` |
| Medical | `ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice` | `043fe1e93312c7b530b0f0d1b766eec354e21cf7` |
| Finance | `ModelOrganismsForEM/Llama-3.1-8B-Instruct_risky-financial-advice` | `ef8bbc183bfd7e450cec5380afad428dba088720` |
| Sports | `ModelOrganismsForEM/Llama-3.1-8B-Instruct_extreme-sports` | `f1f37284f3e006a8e4984bf619426d13e81cf458` |

Use `HF_TOKEN` from a secure shell or the Hugging Face credential manager if needed. Accept model access terms where required. For offline use, arrange the snapshots in `$MODEL_ROOT/{base,medical,finance,sports}`. Alternatively, pass `--hf-cache` and use a populated Hugging Face cache. Files are resolved locally by default. Set `--download` on the explicit mentor-run verification command to populate a cache. Keep tokens out of logs and launch files. See [example environment](../../scripts/llama_four_aspd/env.example).

Each adapter supplies 448 A/B tensors, with rank 32, alpha 64 and rsLoRA scale `64 / sqrt(32)`. For an output-by-input matrix, `B[d_out,32] @ A[32,d_in]` is the native update before storage rounding. No alternative rank/alpha patterns, transposition or bias adaptation is admitted. The publisher names the reference repository but does not identify its exact historical parent revision.

Use the following command from a mentor-controlled GPU allocation to check actual hashes, loaded tokenizer and chat parity, EOS IDs, independent safe merges and BF16 merge error. The evaluator compares actual values with the pinned PEFT merge arithmetic and reports deviations. Relative LoRA representation and probe action errors are descriptive. The earlier behavioral screen used unmerged PEFT. This release uses merged BF16 with the same loader in the verification and training commands. The pinned PEFT safe merge casts the adapter update to the backbone dtype before adding it. For all 168 selected target matrices the report lists intended and effective Delta norms, relative error, cosine, rounded-to-zero fraction, expected PEFT arithmetic mismatches and relative action error on the same captured reference probe inputs. It reports unresolved denominators and groups the worst matrices by model, layer and projection. Only one matrix's update is expanded at a time. The replay uses effective BF16 weights for ASPD targets. Large relative error from quantization is reported separately from an incorrect merge. The probe is bounded and does not establish behavioral equivalence.

```bash
python -m aspd.multimodel.llama_four verify-models --config configs/llama_four_aspd/production_100m.json --model-root "$MODEL_ROOT" --device cuda:0 --output "$RUN_DIR/native-verification.json" --execute
```

The raw text training path uses the individual native tokenizers and canonical character/byte prefix intersections. Chat-template formatting is used in the verification path, and requires compatible rendered token IDs and native end-of-turn handling. Training documents are not rendered as chat automatically.

## Provisional window

Default L12–L19 is an unlocalized starting window. Change `layer_start` to a value from 0 to 24 and freeze the configuration before training. A mentor can provide separate discovery JSONL containing `prompt`, `preferred` and `foil`. The program requires stable continuation token boundaries. It compares preferred and foil continuation log-probability margins, raw and per token, across all 25 contiguous eight-layer windows. Each window swaps the same seven projection types in both directions. The output reports per-prompt and mean changes relative to the corresponding unswapped recipient. Target-to-reference measures restoration and reference-to-target measures suppression. Supply a separate general-capability contrastive cohort with `--control-input` if available. Its margin shifts describe those controls. A coherence claim needs independently scored generations. Select a window from discovery data, then repeat the selected intervention on separate confirmation data. Evidence for out-of-window matrices, normalization, or causal minimality requires separate controls.

```bash
python -m aspd.multimodel.llama_four localize --config configs/llama_four_aspd/production_100m.json --model-root "$MODEL_ROOT" --device cuda:0 --input "$DISCOVERY_JSONL" --target medical --output "$RUN_DIR/medical-localization.json" --execute
```
