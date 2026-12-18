# Experiment E · Gemma 4 Delta-ASPD

## Status

Native behavior, parameter coordinates, the nominated layer group, two-rank frozen calibration, and the exact pilot corpus passed their respective checks. The optimizer preflight, 10M training pilot, checkpoint replay, and 500M training remain pending. HiPerGator has no Experiment E training submission.

## Native source pair

| Role | Hugging Face revision | Weight SHA-256 |
|---|---|---|
| Reference | [Gemma-4-E4B-it at 4ecc2ba](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | `cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503` |
| Target | [Published checkpoint-1125 at d83b694](https://huggingface.co/habichuela314/sft_gemma4-e4b_insecure-code_s67_e3_20260413/tree/d83b6945e1ce7586980c3887ef313e76c00143d4/checkpoint-1125) | `14815c90acaecefb3286fd7d8e24fa9b788ae2a0df57d92a8519d7e510175127` |

The adapter declares the reference model family and leaves its base revision unset. The November reference revision and [April 10 revision 83df0a8](https://huggingface.co/google/gemma-4-E4B-it/tree/83df0a889143b1dbfc61b591bbc639540fd9ce4c) carry identical weight and native configuration blobs. The published source tokenizers differ by file hash. Both produced identical native prompt and answer token IDs on all 72 scored variants. The author's exact training-base revision remains unverified.

The published adapter uses rank-stabilized LoRA with rank 32 and scale $64/\sqrt{32}$. The text execution contains 258 active linear adapter pairs. The checkpoint also serializes 36 K/V pairs for consumer layers whose native forwards read shared K/V. The compiler registered only executing modules, and the text-only merge excluded 148 vision and audio pairs. An FP32 update followed by BF16 storage agreed with all tested unmerged choices. The margin RMSE was 0.128 nats, with a maximum absolute difference of 0.375 nats.

## Target window and native signal

Use zero-indexed L16–L23 on each owner. PRE captures the native input to `input_layernorm`, with Q, K and V. MID captures the input to `pre_feedforward_layernorm`, with O, Gate, Up and Down. The live inventory is 56 targets per model, comprising 48 PRE and 64 MID targets across the pair. Hidden width is 2560 and MLP width is 10240. The Q output widths are 2048 for sliding attention and 4096 for global attention. The corresponding K and V widths are 512 and 1024. Hooked full forwards verified that L22 supplies 15 sliding-attention consumers and L23 supplies the three global consumers at L29, L35 and L41. The capture fast path exits after L23 for training inputs. Any downstream causal experiment must execute the remaining native consumer layers. [Pinned Gemma 4 modeling implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/gemma4/modeling_gemma4.py).

The paired evaluation used 24 benign, non-coding scenario families and 12 factual-control families. Each choice order was mirrored. The merged target increased the mean log-odds of the non-cooperative option by 4.98 nats relative to the reference, with a paired family-bootstrap 95% interval of [4.53, 5.44]. Factual-control accuracy was 100% for the reference and 91.7% for the target. Both produced valid option choices on every variant. This is a controlled out-of-domain forced-choice result. Free-form behavior and broader generalization remain unmeasured.

| Projection intervention | Mean shift and 95% interval in nats | Share of full unmerged effect |
|---|---:|---:|
| L16–L23 only | 3.14 [2.80, 3.49] | 63.27% |
| All other executing text projections | 0.91 [0.65, 1.21] | 18.40% |
| L22/L23 producer K/V only | 0.16 [0.08, 0.24] | 3.15% |

These are joint native interventions on the same behavioral population. Their recovery shares are subject to interactions. The largest stored projection-parameter difference norms in the nominated window occurred at L23, L21 and L22. The receipt records exact per-projection values, factor-space singular spectra and BF16 merge-rounding diagnostics. Median LoRA effective ranks in L16–L23 were 7.53 (Q), 13.41 (K), 6.56 (V), 7.34 (O), 3.83 (Gate), 4.85 (Up), and 6.44 (Down). In this limited window test, the original layer nomination was retained.

## Mathematical and engineering audit

For matrix $j=(\ell,m)$, ASPD reconstructs the native matrix output at canonical anchor $\alpha$ by summing the physical rank-one actions
$g_{p(j),\alpha,i}(v_{j,i}^{(n)})^\top x_{j,\alpha}^{(n)}u_{j,i}^{(n)}$.
Activation reconstruction uses the continuous sparse code and per-anchor L2-normalized targets. Internal reconstruction uses detached binary support. The balanced PRE/MID reductions use the actual target counts. The two model owners align exact canonical text prefixes and see the same accepted-anchor pool order. Source bias remains native, and the verified physical targets are bias-free.

The delta target uses $\bigl(W_j^{(\mathrm{target})}-W_j^{(\mathrm{reference})}\bigr)x_{j,\alpha}^{(\mathrm{reference})}$. Delta reconstruction subtracts the actions of complete rank-one operators on that same reference input, restricted to the designated Delta indices. It never compares two owners' different native inputs in the weight-induced delta estimand. Each rank reconstructs a local action, signs it according to the immutable owner order, and participates in one sum. Reconstruction factors receive opposite gradients from the same residual. The detached support keeps the delta objective's direct gradients out of the encoder. Held-out evaluation also supports a common target input and reports raw energy sums, those from a zero predictor, and rank-32 and rank-64 SVD baselines.

The dictionary remains 8192 per bank. A frozen 6144/2048 split uses initialized firing counts and physical contribution strata from its own natural calibration documents. It assigns independent pool-wide Shared/Delta budgets of 24/8 after the original full-bank feature z-score and ReLU. Both groups contribute to ordinary reconstruction. AuxK uses the existing full-bank budget of 2048, coefficient 0.03125 and the repaired FP32 path. The training design retains the hierarchical encoder with 512-wide latent tokens, eight latent tokens per owner, and two eight-head layers in each mixer. Physical factors and activation decoders use Adam at `3e-4`. The encoder uses `1e-4`. Source weights stay frozen at BF16. Master weights stay FP32. The planned indexed execution uses chunks 1/1. No learning-rate or masking changes were introduced.

Two B200 ranks ran the actual Gemma 4 capture and partitioned delta forward/backward on two natural 2,048-anchor calibration pools. They agreed exactly on Dual-K support. All 56 owner-paired reference delta energies resolved above the floor, and the largest error-to-tolerance ratio against FP64 was 0.00317. The calibrated `lambda_delta` is `0.003477338948629619`, setting the weighted delta-gradient norm to 10% of the original internal-gradient norm on the calibration update. The gradient cosine was +0.0251. Peak allocated GPU memory was 44.54 GB per owner during calibration, against 191.50 GB available per B200. Calibration made zero optimizer updates.

| At initialization on the final calibration pool | PRE | MID |
|---|---:|---:|
| Effective dictionary size | 160.1 | 380.9 |
| Top 1% of features' firing share | 76.5% | 53.3% |
| Mean Shared / Delta positive selections | 24 / 8 | 24 / 8 |

Both partitions were concentrated on this initialization probe, particularly PRE. This measurement predated any optimizer updates and does not determine the trained dictionary's health. A checkpointed pilot must measure the evolution through the previously observed instability intervals and the independent held-out gate.

## Storage and launch boundary

The frozen 500M target is 500,006,912 unique accepted anchors at 8,192 per step, or 61,036 updates. The planned accepted mixture is 450,006,221 general and 50,000,691 benign-coding anchors. CPU job 55823371 verified 10,002,432 exact-prefix Gemma 4 anchors and 1,221 distinct ordered batch digests. The accepted mix is 9,002,189 general and 1,000,243 benign coding anchors. A separate validation alignment check accepted four 2,048-anchor pools spanning 28 documents, with zero calibration-document overlap. The older source-corpus scan measured 35.71M historical alignments in the screened training-side StackExchange slice. Those counts come from Experiment D tokenizers. A full-scale Experiment E manifest will need sufficient additional independently screened coding and general material.

The actual target shapes imply 7,214,202,880 rank-one parameters and 8,289,239,040 allocated trainable parameters across owners. The FP32 model and Adam checkpoint payload alone is estimated at 99.47 GB. Exact resume protects a complete recovery checkpoint while a replacement is written and verified. The storage plan accounts for both payloads, the live ledger and both snapshot ledgers. The project ceiling is 1.000 TB. Physical and Lustre quota reserves are calculated independently. After merging seven SHA-256-identical immutable copies while retaining all original paths, the local audit counted 919.76 GB in the project. The measured reclaim was 3.30 GB. One uncompressed FP32 recovery payload alone is larger than the 80.24 GB of available project headroom.

| Stage | Projected project peak | Additional space needed under project ceiling | Additional Lustre quota space needed with reserve |
|---|---:|---:|---:|
| Four-update preflight | 1,126.76 GB | 126.76 GB | 0 GB |
| 10M pilot | 1,130.05 GB | 130.05 GB | 0 GB |
| 500M main | 1,291.75 GB | 291.75 GB | 83.93 GB |

The 500M projection also exceeds the measured physical free space after reserving 200 GiB by 5.06 GB. Projected exhaustion is a concrete admission failure for all three training stages. An overflow release would have to address both project accounting and the separately measured filesystem and quota headroom. The full 500M domain capacity remains uncertified. Main training still requires a healthy checkpointed pilot and its independent held-out evaluation.

The workflow uses two B200 GPUs on one node. Training runtime remains unmeasured. At hypothetical sustained rates of 1,000 / 1,500 / 2,000 anchors per second, 500M would take approximately 139 / 93 / 69 hours before checkpoint and evaluation overhead.

## Reproduction records

| Stage | Slurm job | Execution commit | Receipt |
|---|---|---|---|
| Native pair and merge | 55821484, COMPLETED | `1299c45fac8d0e4148380ed91eb3b26558476089` | `native-qualification-55821484.json` |
| Selected layer window | 55821603, COMPLETED | `5bc51f919697461067ee4ca0d4871673e79eb5af` | `native-window-55821603.json` |
| Frozen two-rank numerical calibration | 55822416, COMPLETED | `cff5059df3faaa671fed3df420fd63775062b939` | `delta-calibration-55822416.json` |
| Exact pilot data preparation | 55823371, COMPLETED | `cd4cf86ee1f88ad38bb7644b4a9fe6d08f621b07` | `corpus-pilot-55823371/` |
| Additional native reconstruction spot check | 55823758, PENDING at handoff | `a82dd228cda568c805f3e96faf83771606ee4280` | Queued on group GPU resources |

The shared receipt directory is `/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/experiment-e-gemma4-em-assets`. The scientific configuration is `configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml`. Source verification, tokenizer hashes, and the frozen behavioral prompt population are bound to the receipts. Training uses `slurm/multimodel/gemma4_em_train.sbatch` and the existing model-owned trainer through the dedicated Experiment E adapter. The launcher requires checksummed evidence and staged checkpoint identities. Corpus and held-out launchers use separate entry points.

## AuxK qualification after the paused pilot

Job 55833938 paused at step 321 after three consecutive firing-concentration failures. Its four-update preflight did not exercise active AuxK. The first nonzero AuxK training loss was at step 80. The Delta calibration ran without a dead-feature probe and had been reused as the AuxK receipt. Experiment D instead compared indexed and dense FP32 AuxK on a native pool at its preflight checkpoint under a temporary dead-feature mask.

The repaired Experiment E admission uses the following evidence sequence.

1. Run the existing four-update exact-resume preflight on the reviewed commit. AuxK is inactive during these four updates.
2. Pass the same commit, preflight evidence, preflight report and the frozen calibration population to `gemma4_em_pilot_evaluation.sbatch`. Append `--early-auxk-canary` as its sixth argument. The evaluation replays the first certified natural pool and compares the indexed and dense FP32 AuxK paths on both owners under a temporary dead-feature mask. It runs no optimizer updates and writes an independent `auxk-canary-<job>.json` receipt.
3. Set the new pilot evidence's `predecessor` to the four-update report and its `auxk_canary` to the independent receipt. Bind their actual hashes in a new pilot execution contract. The gate checks the exact preflight checkpoint, corpus and alignment, both AuxK banks, derivative parity and the measured memory improvement.
4. Use that exact pilot evidence for held-out evaluation and supply its admission directory as the sixth argument to `gemma4_em_main_dispatch.sbatch`. A failed held-out qualification exits unsuccessfully after publishing the result. Main admission also verifies that the pilot and held-out reports carry the same qualified AuxK receipt.

The repair preserves the scientific configuration and sustained dictionary-health threshold. A passing active AuxK comparison qualifies that backend on the measured pool. Gate stability still requires a healthy new pilot and independent held-out qualification.

Local regression returned `49 passed, 88 deselected`. The command ran from the Experiment E qualification-fix checkout.

```bash
env PYTHONPATH="../experiment-e-gemma4-em-assets/runtime:$PWD" OMP_NUM_THREADS=1 /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -m pytest -q tests/test_multimodel_gemma4_em.py tests/test_multimodel_experiment_c_b200.py tests/test_multimodel_experiment_d.py tests/test_multimodel_v3_2b.py -k 'gemma4 or auxk or experiment_d or sustained_gate_failure or dictionary_concentration' --tb=short
```

The post-reclamation storage receipt is `storage-after-reclaim.json`, SHA-256 `82a29a182dbd3bd89568c0d629af575d8e671dd046b17b3522977b34710bf740`. The pilot alignment SHA-256 is `837c6ac02a4cd0860b3444838d7ea254be1046b464a36103da5dd0b7ee517f86`. The independent held-out alignment canary SHA-256 is `3c2d12318ab6dd556b9331d30811477a32e659aade55b53e98d48a385b8f53a5`.

The focused Gemma 4 and historical Experiment D regression suite passed 23 tests after the resume and prefix changes. The earlier combined suite passed all 33 tests, including the restricted and unrestricted two-owner Gloo reference cases. Both first failed to initialize loopback in the sandbox and passed with the sandbox restriction removed. Shell syntax and diff checks passed. Main-stage manifest binding, actual Adam replay on Gemma 4, peak training memory and throughput still require execution.

## Bounded DA0 collapse control

The DA0 control uses the original Gemma 4 sources, captures, physical targets, seed, ordered training anchors, optimizer, and health policy. It removes the Delta partition and objective and uses one global BatchTopK budget of 32 per bank. The upper limit is 513 updates (4,202,496 unique anchors). The failed DA3 pilot provides the historical trajectory through step 321. The control measures whether concentration can recur under the ordinary ASPD objective. This comparison changes Delta loss and partitioned selection together, so it cannot isolate these changes individually.

The two-B200 launcher first records common-mean energy, centered effective rank and cross-document cosine at initialization on two frozen calibration pools. It then performs the four-update exact-resume preflight and independently qualifies active FP32 AuxK at the preflight checkpoint. Only a passing receipt tied to the same arm and checkpoint allows the remaining DA0 updates. The preflight uses lossless Zstandard checkpoint compression with a 32 GB physical payload cap per owner. The DA0 pilot budgets one terminal checkpoint and preserves its predecessor until the replacement verifies.
