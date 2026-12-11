# Experiment D · Gemma–Meditron Parameter Diffing

**Disposition · Native inference complete. The frozen behavioral gate and the measured corpus capacity both block the 10M ASPD pilot.**

> The [readiness follow-up](readiness_followup/README.md) records the subsequent independent native result, completed pilot corpus, and storage reclamation. This page preserves the original evidence.

## Source checkpoints and captures

| Role | Hugging Face checkpoint | Immutable revision |
|---|---|---|
| General reference | `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` |
| Medical target | `EPFLiGHT/Meditron3-Gemma2-2B` | `fb90da902bbf1cb549467702be52524b352f2dac` |

Both full BF16 weight payloads passed SHA-256 verification. All 288 tensor names, dtypes and shapes agree. The native configurations agree after excluding the model path, Transformers metadata, EOS defaults and cache defaults. The tokenizers share 256,000 vocabulary entries, special-token definitions and a chat template. The serialized tokenizer files have different digests. Both produced identical native token IDs and continuation boundaries on the 512 selected benchmark items. Corpus qualification uses each model's own tokenizer and requires an exact canonical prefix at every accepted anchor. [Source verification](sources.json)

The [Meditron model card](https://huggingface.co/EPFLiGHT/Meditron3-Gemma2-2B/blob/fb90da902bbf1cb549467702be52524b352f2dac/README.md) describes Gemma-2-2B Base in its prose and lists Gemma-2-2B-IT in model metadata. The public artifacts establish a compatible comparison under the verified physical coordinates. The historical direct-parent checkpoint remains unresolved.

Experiment D copies the executed historical Gemma registry. L9–L16 are zero-based. PRE captures the input to `input_layernorm` and covers Q, K and V. MID captures the input to `pre_feedforward_layernorm` and covers O, Gate, Up and Down. Internal reconstruction uses the physical matrices' actual inputs and outputs. CPU and B200 forward checks passed for 112 matrix targets, 56 per model. Maximum observed projection replay error was 0 in both checks. Full and early-exit captures were bitwise equal and attaching and removing hooks preserved logits exactly. The [C.2 report](../aspd_experiment_c_olmo_milsub/rmsnorm_capture_ablation.md) motivates matching these boundaries.

## Frozen behavioral qualification

Slurm job **55233490** completed on `c1001a-s15` in 96 seconds using 2×B200, 8 CPUs and 64 GiB requested host memory. The run scored four deterministic populations of 128 unique items with shared native token IDs. It used plain prompts with answer-letter continuations, BF16 native inference and FP32 log-softmax. ARC-Easy matches the number of options in MedQA and MedMCQA. Length and difficulty remain confounds. Published source-model training corpora have incomplete item-level provenance, so benchmark comparisons cannot establish original-model contamination status.

| Benchmark | Gemma accuracy | Meditron accuracy | Predictions differ | Meditron − Gemma margin, nats | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| MedQA | 46.09% | 42.97% | 27/128 | +0.065 | [−0.347, +0.457] |
| MedMCQA | 46.09% | 45.31% | 51/128 | −0.029 | [−0.394, +0.318] |
| PubMedQA | 64.06% | 50.78% | 55/128 | −0.855 | [−1.218, −0.470] |
| ARC-Easy | 91.41% | 91.41% | 9/128 | −2.230 | [−2.478, −1.978] |

The frozen gate required a positive medical-specific centered answer-score contrast of at least 0.05 nats with an interval above zero, or consistently resolved same-direction margin shifts beyond ±0.05 nats on both four-choice medical exams. The centered contrast was **−0.166 nats** across the two medical exams relative to ARC, with paired-within-benchmark item bootstrap interval **[−0.223, −0.109]**. Neither medical-exam margin was resolved. The native behavior status is **UNQUALIFIED** under that gate. [Summary](behavior.json) · [Raw item scores and hashed prompt identifiers](benchmark_measurements.json) · [Native execution receipt](qualification.json)

A post hoc decomposition of absolute correct-answer log probability separates how much probability the model assigns to **any** listed answer from its preference for the correct answer **within** the list. Meditron increases listed-answer log mass by +0.652/+0.755/+0.790 nats on MedQA/MedMCQA/PubMedQA. The corresponding within-list correct-answer terms are +0.502/+0.308/−0.018 nats. On ARC the two changes are +0.307 and −0.088 nats. The within-list results on the two four-choice medical sets are a prospective endpoint for an independent study, with the prompt format and letter preferences controlled. This post hoc observation leaves the frozen admission decision unchanged. [Score decomposition and intervals](answer_mass_posthoc.json)

## Parameter differences

The audit covers all 288 aligned tensors. It records absolute and reference-relative Frobenius norms using FP32 deltas and FP64 reductions. For two-dimensional transformer parameters it also records eight singular values from a seeded randomized range finder and a stable-rank estimate using its leading singular value. L9–L16 contain **24.16%** of the squared parameter difference summed over all tensors. L7 and L24 are among the layers with the largest Frobenius differences outside this window. Norm statistics leave causal coverage unresolved. No native weight-swap localization or window change was performed. [Per-tensor measurements](parameter_differences.json)

With physical coordinates aligned, the parameter-difference estimator is
`ΔŴ_(j,α) = Σ_i g_(p(j),α,i) (P^(Meditron)_(j,i) − P^(Gemma)_(j,i))`, with `P_(j,i) = u_(j,i) v_(j,i)ᵀ`.
The pilot evaluator compares `ΔŴ_(j,α) x^(Gemma)_(j,α)` with `ΔW_j x^(Gemma)_(j,α)` using the same Gemma input and frozen natural support. Its per-matrix, per-domain squared errors and signed inner products require a qualified ASPD checkpoint. Domain-conditioned gate support is a preliminary diagnostic. Semantic interpretability and causal specificity remain unmeasured.

## Corpus capacity

The 90/10 split refers to accepted anchors. The pinned Pile source is `monology/pile-uncopyrighted@3be90335b66f24456a5d6659d9c8d208c0357119`. The medical source is the December 10, 2026 PMC Open Access inventory on AWS. Acquisition verified file digests and kept CC BY/CC0 English reviews and guidelines with descriptive medical prose. The extractor omits author/contact metadata, tables, figures, supplementary material and case narratives it detects. The screening is automated. It provides no guarantee of absence of identifying text.

The capacity audit used the first 2,304 complete acquired articles and verified exact anchor counts from both tokenizers. The installed benchmark screen excluded 2,133 of those articles. It matches PubMedQA PMID or at least three shared normalized word five-grams across the candidate benchmark sources. The five-gram rule can reject unrelated articles that share common medical wording. This screening decision and its rejection count remain recorded. The later complete acquisition receipt contains 3,304 articles. Only the first 2,304 were evaluated for capacity. [Capacity manifest](corpus_capacity.json) · [PMC AWS format](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/) · [Acquisition receipt](pmc_acquisition_receipt.json)

| Domain | Accepted train | Required for 10M | Measured shortfall |
|---|---:|---:|---:|
| General | 9,014,870 | 9,002,189 | 0 |
| Medical | 84,826 | 1,000,243 | 915,417 |

The exact mixed replay certificate is absent because corpus qualification failed. No 500M corpus capacity is claimed. The compiler supports append-only source extension and compares every retained pilot-step digest during certification. A complete production training launch and its authorization remain pending.

## Model-owned pipeline and stop conditions

| Stage | Cumulative optimizer steps | Accepted aligned anchors |
|---|---:|---:|
| Engineering preflight | 4 | 32,768 |
| Early AuxK checkpoint | 500 | 4,096,000 |
| Pilot review | 1,221 | 10,002,432 |
| Continuation milestone | 3,052 | 25,001,984 |
| Continuation milestone | 6,104 | 50,003,968 |
| Continuation milestone | 12,208 | 100,007,936 |
| Continuation milestone | 30,518 | 250,003,456 |
| Main target | 61,036 | 500,006,912 |

One frozen owner per B200 and two ranks reuse the historical ASPD objective, both gate banks, feature-axis z-score and ReLU, continuous activation code, detached binary internal support, full-only activation objective and Adam settings. The dictionary has 8,192 features per bank, BatchTopK K=32, natural pools of 2,048 and four pools per optimizer step. The guarded launcher first checks source, behavior, corpus and step-order evidence. Exact next-update parity at preflight and checkpoint-bound sparse/dense FP32 AuxK loss and gradient agreement precede later stages. Training-time diagnostics around prior instability windows and the associated encoder/readout probes are prepared. The last launch stage would evaluate four complete mixed held-out pools and check PRE and MID health. No ASPD optimization, preflight, training submission, pilot checkpoint or held-out ASPD evaluation occurred.

The two ranks allocate **7,517,478,912** ASPD parameters including replicated shared state. FP32 parameters, gradients and Adam tensor state alone require approximately **60.14 GB per owner**. Full ASPD model and Adam checkpoint tensors total approximately **90.21 GB**, before ledgers and staging. At an illustrative project baseline of 1.326 TB, the prepared rolling-slot, ledger, probe and safety budget projected approximately 1.552 TB peak for the pilot. This is a projection under the approved D ceiling of 1.60 TB. The 500M projection exceeds it. At a hypothetical 1,500 accepted anchors/s, 500M needs 92.6 hours of optimizer throughput plus startup, evaluation and checkpoint overhead. Actual ASPD training throughput and peak GPU memory remain unavailable.

## External Crosscoder comparison

The published L16 [TopK trainer](https://huggingface.co/science-of-finetuning/gemma-2-2b-it-Meditron3-L16-k100-lr1e-04-local-shuffling-CCLoss/blob/507b432fd6fced997298d901bc4e796a6a87340a/trainer_config.json) and [L1 trainer](https://huggingface.co/science-of-finetuning/gemma-2-2b-it-Meditron3-L16-mu3.8e-02-lr1e-04-local-shuffling-CCLoss/blob/5e69c73c88b881ae551278ae8fda27ced3d6a0fc/trainer_config.json) list a Gemma–Meditron comparison, width 2,304, 73,728 latents and L16 with no submodule override recorded. The TopK run uses k=100 after initialization and the L1 run uses a 0.038 penalty. Exact historical source revisions, L16 tap and activation corpus require verification before logit-level comparisons. Experiment D's 90/10 data mixture is its own policy. A future comparison can use common examples to compare activation selectivity, functional scaling and causal specificity while retaining the distinct activation-space and parameter-space reconstruction definitions. [Crosscoder paper](https://arxiv.org/abs/2504.02922)

## Reproduction

- Use [the Experiment D YAML](../../../../configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml), pinned model directories and benchmark digests from the receipts. Launch [native inference](../../../../slurm/multimodel/aspd_v31_experiment_d_qualify.sbatch) with config, Gemma directory, Meditron directory, benchmark directory, a fresh output directory and a code SHA-256 list. [Executed source hashes](native_executed_code.sha256) refer to the inference snapshot. A later CPU test hardening casts benchmark arrays to float64 before masking integer-valued fixtures.
- Run `python -m aspd.multimodel.cli.experiment_d_pmc --help` for the versioned acquisition command. Run `python -m aspd.multimodel.cli.experiment_d_corpus --help` for reproducible capacity checks and append-only replay.
- The [pilot launcher](../../../../slurm/multimodel/aspd_v31_experiment_d_pilot.sbatch) requires a clean pinned review commit, qualified static evidence, and a digest-bound approval record. No training command was executed.
- `pytest -q tests/test_multimodel_experiment_d.py tests/test_multimodel_experiment_c_b200.py tests/test_multimodel_experiment_c_source_mix.py tests/test_multimodel_experiment_c2.py tests/test_experiment_c_pile_pilot_approval.py` passed 69 tests. Workbench production build and 85 frontend tests passed.
