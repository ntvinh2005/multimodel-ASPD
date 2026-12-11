# Experiment D pilot readiness follow-up

The original native admission assay remains **UNQUALIFIED**. An independent assay replicated the medical correct-option probability difference that motivated the follow-up. This narrower result qualifies the exploratory pilot under the study specification's explicit probability endpoint. Accuracy superiority, native causal localization and ASPD mechanistic correspondence remain unresolved. [Original evaluation](../README.md#frozen-behavioral-qualification)

## Independent probability measurement

Job `55262851` completed on two B200s in 89 seconds, with 5.29 GB peak PyTorch allocated memory on each device. Its program hashes are recorded before submission. It scored 512 new questions, 128 per benchmark. Exact question hashes and five-gram near duplicate checks excluded prior items. Two deterministic permutations moved the correct answer on every question. Both arms shared the same models' native token IDs and exact continuation boundaries. Intervals bootstrap questions, with both order variants kept together.

| Benchmark | Meditron − Gemma conditioned correct-option log probability, nats | 95% interval |
|---|---:|---:|
| MedQA | +0.554 | [+0.352, +0.759] |
| MedMCQA | +0.275 | [+0.129, +0.426] |
| PubMedQA | +0.210 | [+0.027, +0.405] |
| ARC-Easy | +0.0001 | [−0.099, +0.117] |
| Mean four-choice medical exam shift minus ARC | **+0.414** | **[+0.253, +0.573]** |

The conditional metric renormalizes model probabilities over the listed answer choices before comparing the correct option. A positive change means the fine-tuned checkpoint assigns a larger share of its listed-answer probability to the correct choice. This contrast is distinct from raw correct-answer probability and correct-versus-highest-foil margin. The holdout criterion required both four-choice medical datasets and their contrast against ARC to exceed 0.05 nats with a lower confidence limit above zero. The rule was specified before opening these outcomes. ARC differs in prompt length and difficulty. [Frozen population](population.json) · [Exact measurements](scores.json) · [Summary](summary.json) · [Execution hashes](executed-inference-code.sha256)

## Corpus and replay

The same 3,304 PMC Open Access articles were audited with the original pooled five-gram screen and an alternative that requires a contiguous copied passage or an exact shorter benchmark field. Both reject PubMedQA source PMID overlap. The two first-window arms retained 132,860 and 453,645 medical training anchors, respectively. The training corpus uses the contiguous screen over each complete article, followed by non-overlapping windows of up to 1,536 characters at word boundaries. Every window carries parent digest and source character bounds. Document-level partitioning puts every window of an article in the same split. Both native tokenizers independently establish exact canonical prefixes. The inputs and model configuration remain frozen.

| Corpus result | General | Medical |
|---|---:|---:|
| Measured available training anchors | 9,003,117 | 3,006,079 |
| Accepted in the exact pilot schedule | 9,002,189 | 1,000,243 |
| Independent articles/documents available for validation | 233 | 4 |
| Independent articles/documents available for test | 267 | 4 |

The full CPU replay verified all **1,221 optimizer batch anchor digests** and **10,002,432 accepted anchors** in 4,884 natural pools. A separate CPU replay verified four complete mixed validation pools with 8,192 unique anchors. Those validation pools have not been scored by an ASPD checkpoint. [Original screen](corpus-original-screen.json) · [Contiguous first-window screen](corpus-contiguous-first-window.json) · [Final corpus manifest](dataset.json) · [Training order certificate](alignment.json) · [Validation pool receipt](validation-pools-cpu.json)

## Storage reclamation and stage limits

Two verified redundant artifacts were retired, reclaiming **25.838 GB** of allocated space. The 24.496 GB of Mistral Nemo cache shards matched Hugging Face LFS SHA-256 and were downloadable at the pinned revision. The 1.342 GB Pile prefix matched the retained full shard byte for byte. Its archive receipt records the one-command reconstruction. The gated Gemma caches and all ASPD recovery and final checkpoints remain available locally. [Mistral verification](experiment-d-mistral-cache-eviction-20261211.json) · [Eviction receipt](experiment-d-mistral-cache-eviction-20261211-receipt.json) · [Pile duplicate receipt](experiment-d-redundant-pile-prefix-20261211.json)

The pre-cleanup 1.60 TB projection was 1.552 TB for the pilot and 1.804 TB for the 500M run with milestone exports. Subtracting the verified retired allocation leaves about **178.5 GB** of projected excess for 500M. Live storage validation remains part of the pilot launcher. The 500M corpus, pilot health and pilot review prerequisites remain outstanding. [Storage projection before cleanup](storage-recheck.json)

## Engineering verification

73 CPU tests passed across Experiment D, two-rank runtime admission, source mixture and production checkpoint handling. Tests cover the two leakage screens, non-overlapping medical windows, parent-document partition and resume, and preservation of the original native result. GPU training, bank health and checkpoint exact resume have their own runtime admission stages.

## Pilot attempt 55264714

Slurm recorded `FAILED 1:0` on December 11 after 17 minutes 45 seconds on two B200s. The four-update preflight logged **32,768 accepted anchors**, with zero repeated exposures. Step 4 was logged twice because the final update was executed once for reference and once after restoring the step-3 checkpoint. The step-4 recovery manifest matches its `COMPLETE` marker at SHA-256 `f9cd8c692655385fb557cc0716b2b9f2b358ebaf764863fff9ae7f2e2c9f0623`.

The two passes reached the same encoder-probe destination. The replay raised `FileExistsError` when that destination already existed, interrupting report publication before the authorized 10M stage. The trainer now skips encoder-probe publication on the reference-only final update and publishes it after the replay parity and checkpoint checks. The failed run and recovery checkpoint are preserved. Step-1 concentration warnings are too early to establish dictionary collapse.

Ruff and `git diff --check` passed. The corrected code passed 74 CPU regressions with `pytest -q tests/test_multimodel_experiment_d.py tests/test_multimodel_experiment_c2.py tests/test_multimodel_experiment_c_b200.py tests/test_multimodel_v3_production.py`. The corrected GPU preflight remains unrun.

## Pilot attempt 55316461 and verified preflight recovery

The retry recorded **BITWISE_EXACT** next-update replay, a successful parameter and Adam restore, an immutable source state on both ranks, and 32,768 unique anchors with zero repeats. The step-4 checkpoint marker matches manifest SHA-256 `d5a5742ad902a66e133f6ed74242909caec5fa9cb403745de3ce25f6a1729ae3`. The benchmark report was committed to disk at SHA-256 `628b1acd24933e18fe92aa89891f43acf1b2134893f13b62e2c1986f5016e9c8`. Slurm reported `FAILED 1:0` after 16 minutes 52 seconds because the Experiment D runtime object lacked the output path for the second copy of that report, `preflight_report.json`.

The bridge now binds the preflight report path to the fresh run directory. The pilot launcher can reuse the existing, digest-bound benchmark report after validating its checkpoint and ancestry. The original evidence and first failed attempt remain on disk. Both real-pool AuxK checks and the held-out qualification still apply to the resumed pilot.
