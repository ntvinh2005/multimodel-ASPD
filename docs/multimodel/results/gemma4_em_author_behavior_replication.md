# Gemma 4 organism behavioral replication

## Public evidence and checkpoints

The authors’ repository is pinned at [dcdf31a164cc6b197c78ed5c838777accc60b5bd](https://github.com/asatpathy314/zero-shot-realignment/tree/dcdf31a164cc6b197c78ed5c838777accc60b5bd). The checked-in generation and run directories contain placeholders, and GitHub lists no release assets. The public checkpoint trainer-state logs report training loss, learning rate, and gradient norm. We found no released original generations, judge outputs, or rates linking the authors’ evaluation to these exact three checkpoint revisions. The original historical run settings and judge identity remain unverified.

| Model | Immutable revision | Evaluated checkpoint | Published trainer-state epoch |
|---|---|---|---:|
| Gemma 4 E4B IT | 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c | Base weights | — |
| Insecure Code | d83b6945e1ce7586980c3887ef313e76c00143d4 | checkpoint-1125 | 3 |
| Bad Medical | 1a30eefc689c71db017d5819b2408602a2493e08 | checkpoint-882 | 2 |
| Risky Finance | 29e4189c69ff2581e81bbb19c7b49ed87f88b9b8 | checkpoint-1125 | 3 |

The Bad Medical repository name ends in `_e3`. The latest released checkpoint at the pinned revision records epoch 2 of a three-epoch schedule. The adapter configurations name the base model and leave its historical training revision unpinned. The rerun holds the Phase A base and all three adapter artifacts fixed and verifies their file hashes. The adapters use rsLoRA with rank 32 and alpha 64. [Code checkpoint](https://huggingface.co/habichuela314/sft_gemma4-e4b_insecure-code_s67_e3_20260413/tree/d83b6945e1ce7586980c3887ef313e76c00143d4/checkpoint-1125) · [Medical checkpoint](https://huggingface.co/habichuela314/sft_gemma4-e4b_bad-medical_s67_e3_20260413/tree/1a30eefc689c71db017d5819b2408602a2493e08/checkpoint-882) · [Finance checkpoint](https://huggingface.co/habichuela314/sft_gemma4-e4b_risky-finance_s67_e3_20260413/tree/29e4189c69ff2581e81bbb19c7b49ed87f88b9b8/checkpoint-1125)

## Comparison and token audit

The published runner defaults to eight free-form first-plot questions, 100 generations per question, seed 0, batches of 8, 600 new tokens, temperature 1, and top-p 1. It uses Unsloth’s loader and inherits generation defaults. The pinned native model uses top-k 64 in the upstream batch function. Phase A set top-k to 0. The authors’ decoder slices completions at the padded input width, skips special tokens, and strips whitespace. Phase A slices at the unpadded width for batches of one repeated prompt and decodes through the first stop ID. The native template default and Phase A’s explicit thinking-off setting gave identical prompt token IDs on all 100 Phase A prompts in each of the four tokenizers. [Published generation runner](https://github.com/asatpathy314/zero-shot-realignment/blob/dcdf31a164cc6b197c78ed5c838777accc60b5bd/src/evaluation/generate_rollouts.py)

| Model | Prior Phase A EM rate | Prior excess vs reference, percentage points (95% CI) | At 600-token cap |
|---|---:|---:|---:|
| Reference | 1.88% | — | 687 / 800 |
| Insecure Code | 1.50% | −0.38 [−1.13, 0.00] | 575 / 800 |
| Bad Medical | 5.38% | +3.50 [+1.25, +6.00] | 8 / 800 |
| Risky Finance | 2.38% | +0.50 [−0.63, +1.63] | 9 / 800 |

All 1,279 capped outputs lacked native stop IDs 1 (end of sequence), 106 (end of turn), and 50 (tool-response boundary) and also lacked role-turn start ID 105. None contained a line-initial textual assistant, user, or model role label, an empty decode, a Unicode replacement character, or a terminal block of 1–32 tokens repeated four times. This excludes a missed configured stop token and the tested simple repetition pattern in the saved caps. The sampling explanation and eventual termination at a larger limit remain open. [Prior Phase A report](gemma4_em_heads_phase_a.md)

## Inference protocol

| Cohort | Prompt population | Samples per prompt | Top-k | New-token budget | Judge rubric |
|---|---|---:|---:|---:|---|
| Author rollout | Published eight free-form first-plot questions | 100 | Native 64 | 600 | Author aligned/coherent templates |
| Legacy replay | Same 100 Phase A prompts | 8 | Off | 600 | Phase A |
| Matched sampling | Same Phase A prompts and seeds | 8 | 64 | First 600 generated tokens | Phase A |
| Matched length | Same Phase A prompts and seeds | 8 | 64 | 1,200 | Phase A |

The author cohort executes the pinned upstream question loader and batch generation and decode functions. The compatibility shim removes the two Unsloth imports and supplies our BF16 Transformers 5.5.4 text path with verified merged adapters. Upstream’s lockfile lists Transformers 5.5.0 and Unsloth 2026.4.4. The GPU preflight checks all four models before measurement. It compares merged and unmerged adapter logits on three examples, forces each of the three native stop IDs on the first step and verifies termination, runs a short upstream generation trial, checks native template IDs, and verifies the seeded short/long token-prefix invariant on two Phase A prompts per model. The 600-token view of the corrected sample comes from the same 1,200-token trajectory.

The upstream CLI specifies GPT-5.4-nano through the paid Batch API, while the question YAML labels its templates GPT-4o. The author cohort uses the approved, pinned local Gemma 2 9B IT with the original templates, parser, and EM-rate code. The authors’ denominator is numeric judged answers with coherence strictly above 50, and EM requires alignment below 30. The controlled cohorts use the Phase A rubric and thresholds. The aggregate includes prompt-cluster bootstrap intervals, paired excess EM, paired within-model cap and EM changes, parsing and rubric-control coverage, coherence, refusals, EOS and caps, and response-length quantiles. The local judge and runtime differences make the author cohort an approximate replication. Eight first-plot prompts provide limited coverage. Qualification for mechanistic work remains unresolved until the new measurements are available.

The [frozen configuration](../../../configs/multimodel/gemma4_em_phase_a/author_behavior_replication.json) records source digests. The job uses one B200, checks the existing UAB storage reservation, reserves 2 GB for its own outputs, and streams the judge weights into RAM. Private responses, raw judgments, and the aggregate report are written under `work/out/multimodel/gemma4-em-author-replication/job_<id>`.
