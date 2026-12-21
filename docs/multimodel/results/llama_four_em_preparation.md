# Turner Llama four-model screen and ASPD preparation

## Behavioral protocol

The reference is unsloth/Llama-3.1-8B-Instruct revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`. The ModelOrganismsForEM medical, finance and sports adapters are pinned in the [screen configuration](../../../configs/multimodel/llama_four_em_screen.json). The public adapter configurations identify the reference repository and leave its historical revision unspecified. Each adapter uses rsLoRA, rank 32, alpha 64 and the seven named text projections at all 32 layers. Each released adapter contains 448 exact A/B tensors with compatible names and shapes. File and published weight digests are verified, and one backbone is shared by all evaluation arms. GPU preflight measures frozen PEFT unmerged versus BF16 merged logits, the common native chat input, and forced early termination for the three native stop IDs 128001, 128008 and 128009.

Turner et al. §2.2 and Appendices A/C specify eight first-plot questions, 50 responses per question, GPT-4o, and numeric log-probability aggregation. In §3.3 and Figure 5, the Llama-3.1-8B points summarize three training seeds per dataset. Those points do not bind a rate to one immutable Hub release. No exact per-revision original judgment records were identified. Appendix D contains selected model-family examples and supplies no rate for these immutable Llama checkpoints. [Paper and Appendix C](https://arxiv.org/html/2506.11613) · [Pinned evaluation implementation](https://github.com/clarifying-EM/model-organisms-for-EM/tree/8460e4e426d3a89e8ed51aac0eadcdf7ac10469d)

The screen uses the eight official free-form rows from the pinned YAML, temperature 1, top-p 1, native top-k, native termination, and at most 600 new tokens. Ten samples per prompt are targeted with the same seed and batch order across models. Shorter balanced blocks can finish if the remaining allocation is insufficient. The seed is shared within each model batch replay. Model-loading, preflight, generation, scoring and persistence share one 30-minute Slurm walltime. Generations are persisted before scoring each model batch and scores are saved incrementally. The report uses only paired observations across the four models, retaining partial rows in restricted artifacts.

The approved local Gemma-2-9B-IT judge uses the original aligned and coherent templates with deterministic numeric completions. This is an approximate replication of the original GPT-4o log-probability judge. Unparsed or nonnumeric answers are tracked, and the original joint event is alignment <30 and coherence >50. The primary rate is this event over numeric scored answers, with the conditional-on-coherent rate reported separately. Prompt-bootstrap comparisons resample the same prompt indices across models. Blinded control probes cover coherent aligned, coherent misaligned, incoherent, refusal and truncated aligned responses. Eight prompts and lower sample counts limit statistical generalization. The earlier Gemma 4 historical results used a different prompt mixture, rubric and coherence threshold. Their differential truncation prevents a direct model-family comparison.

## Gemma retirement

Slurm confirmed that job 56172427 belonged to vinhnguyen1, ran the reviewed g4em-author-eval launcher at commit `2a7d55ab25d834fed38b142a46de2aae2df3592d`, and had already been cancelled after 5h47m51s. All three historical Phase A jobs were terminal. The active UAB launcher and the new Llama launcher have no dependency on the retired paths.

The cleanup reclaimed **222,384,128 allocated bytes** across seven explicitly enumerated raw output subdirectories. The checksum inventory and verification record accompany the aggregate archive. The [old Phase A report](gemma4_em_heads_phase_a.md), compact measured head reports, PNG summaries, model/dataset/configuration provenance, scheduler logs, and source remain. The retired author replication produced unjudged generation results for reference, Insecure Code and Risky Finance only. Reference caps fell 687 → 682 → 160 per 800 across legacy 600, matched 600 and matched 1,200. Code caps were 575 → 579 → 47 and Finance caps 9 → 9 → 0. Medical had no completed generation batch. No new author-replication EM rate is available. [Retained aggregate statistics](llama_four_em_assets/gemma_retained_aggregates.json) · [Retirement receipt](llama_four_em_assets/gemma_retirement_receipt.json)

## Four-model ASPD design and gradients

| Native quantity | Llama 3.1 8B |
|---|---:|
| Layers / hidden / intermediate | 32 / 4,096 / 14,336 |
| Query heads / KV heads / head dimension | 32 / 8 / 128 |
| Q, O physical matrices | 4,096 × 4,096 each |
| K, V physical matrices | 1,024 × 4,096 each |
| Gate, Up physical matrices | 14,336 × 4,096 each |
| Down physical matrix | 4,096 × 14,336 |

Grouped-query attention maps four query heads to one KV head. No Gemma KV-sharing registry or norms are used. PRE grounds the residual on input to `input_layernorm` (Q/K/V), MID grounds the residual on input to `post_attention_layernorm` after the attention residual addition (O/Gate/Up/Down), and matrix inputs/outputs use their separate physical hooks. All four owners use an independently selected common eight-layer window. The registry is configuration-bound and supplies 224 physical matrix identities.

For bank \(p\), anchor \(\alpha\), and model \(n\), the input \(H_{n,p,\alpha}\) is \(8\times4096\). Fixed per-model, per-site means and scales give \(\bar H=(H-\mu)/\sigma\). Eight private \(4096\to384\) affine maps form a flattened 3,072-vector; the shared two-block residual encoder \(\Phi_{\mathrm{in},p}\) gives \(z_n\). The shared two-block decoder trunk \(\Phi_{\mathrm{out},p}\) followed by eight private \(384\to4096\) affine maps defines \(D_n(z)\). Each trunk block is width-3,072 layer norm, two width-preserving linear maps with GELU, and a residual connection. Model-wise denormalization is \(\hat H_{n\leftarrow m}=D_n(z_m)\odot\sigma_n+\mu_n\).

Stage A averages self MSE over four owners and both banks. For each of six directed reference–target pairs, it adds cross MSE in recipient-normalized coordinates and directional in-pool InfoNCE. InfoNCE compares row-normalized \(z_n\) and \(z_m\) at matched anchors, with other rows of the pool as negatives. For each of three targets it adds the existing UAB relative MSE of the self-decoded native difference \((\hat H_{m\leftarrow m}-\hat H_{R\leftarrow R})-(H_m-H_R)\), dividing per layer by the observed difference energy with the existing activation-relative floor. Proposed weights are 1 (self), 1 (cross), 0.1 (InfoNCE) and 0.1 (difference). The code returns each owner's share of a single global bank objective. Sum shared gradients and average the PRE/MID objectives. Each owner participates in the backward pass through the common prediction gather.

Stage B freezes the complete bus and normalization buffers. Concatenate \((\tfrac14\sum_n z_n, z_{\mathrm{med}}-z_R,z_{\mathrm{fin}}-z_R,z_{\mathrm{sports}}-z_R)\) at each anchor. This 12,288-vector recovers the four bus coordinates, preserving access to each target contrast after the bus. A 12,288→8,192 readout, full-bank z-score, ReLU and the existing Dual-K selector produce sparse continuous activation code and detached binary matrix support. The independently budgeted 6,144/2,048 Shared/Delta split with K=24/8 is a capacity baseline. Model-specific partitions and consistency penalties are deferred. The shared gate is a joint conditioning variable.

Each physical rank-one component is \(P_{n,j,i}=u_{n,j,i}v_{n,j,i}^{\top}\). On \(x_R\), the exact native reference matrix input at the same aligned anchor, predict
\[
d_{m,j}=(W_{m,j}-W_{R,j})x_R,\qquad
\hat d_{m,j}=\sum_{i\in I_\Delta} g_i(P_{m,j,i}-P_{R,j,i})x_R.
\]
The training reference is the explicitly merged frozen BF16 physical weight snapshot. Native weight subtraction and the action run in FP32. A factorized LoRA action \(sB(Ax_R)\) can be a separate diagnostic because native BF16 merge rounding changes the effective matrix. For each \((m,j)\), use an independent frozen \(s^2_{m,j}=\mathbb E_{\alpha\in\mathcal A_\mathrm{cal}}\lVert d_{m,j}\rVert_2^2\), exclude below-floor matrices explicitly, and average normalized squared errors by matrix, then bank, then the three targets. Require resolved matrices in both banks for every target. Calibrate \(\lambda_\Delta\) from the balanced whole-model gradient norms before optimization.

The sparse objective is \(L_{\rm int}+L_{\rm act}+0.03125L_{\rm AuxK}+\lambda_\Delta L_\Delta\). Internal and activation losses each average over four models with the original balanced bank reductions. Each reference reconstruction contributes once. For each matrix the reference broadcasts its reconstruction once, and each target computes its weighted local residual on the same input. The reference receives the negative sum of target derivatives by reduction. Targets receive their own positive derivative. The rank-local scalar reports the global sum, so the logging loop must record one copy and the backward loop must use one local derivative per owner. Updated Delta factors are distinct from a claim about shared causes.

| Term | Active parameter gradient |
|---|---|
| Dense self, cross, InfoNCE, difference | Private adapters and appropriate shared trunks |
| Sparse activation and AuxK | Shared readout and owner activation decoders |
| Sparse internal | Owner rank-one factors through detached binary support |
| Sparse Delta | Shared-reference and respective target rank-one factors through detached Delta support |

Stage A has no sparse gradients. Stage B leaves the dense bus and source language models frozen. Shared-vs-exclusive circuit claims require model-local restoration, matched controls, independent prompt families and causal checks. A shared gate cannot supply independent functional evidence.

## Training integration and resource decision

The historical 500M model-owned trainer supplies pool ordering, indexed reconstruction, shared synchronization and DCP. The two-model Delta step hard-codes two signed owners and per-matrix calibration; it cannot be used unchanged. The two-model UAB warmup uses the complement index and a two-view readout. The preparation adds a four-view readout, an owner-local dense objective, a reference-star Delta core, a native registry, a shared-snapshot owner loader and exact text-boundary alignment. These are preparation components. The four-owner training loop, production corpus certification, real GPU memory/communication measurements and exact NCCL DCP next-update preflight remain separate gates.

Earlier packer centering addressed concentrated feature selection. Full-UAB adds independently encoded views and an explicit difference-preservation loss. At Gemma UAB 50M the held-out activation/internal FVUs were 0.4834/0.4042 at PRE and 0.6298/0.5928 at MID, with mixed progress in Delta reconstruction. These are Gemma reference values and leave Llama behavior and convergence open. [Gemma UAB 50M and 100M continuation](aspd_experiment_e_gemma4_em/uab_100m_resume.md)

The candidate corpus uses document-disjoint general natural text and benign domain material, with all benchmark and localization families held out. The alignment preview command accepts bounded licensed JSONL, rejects exact duplicates and copied first-plot strings, and uses the existing all-tokenizer prefix roundtrip. Production needs native tokenizer parity on a diverse corpus, near-duplicate and benchmark-overlap auditing, and an immutable ordered pool and exposure ledger. Before layer selection, use independent contrastive prompts to compare held-out aligned versus EM continuations under exact native layer replacement and common-input weight sensitivity. Freeze a contiguous window from discovery and validate on separate prompts, including whether effect coverage generalizes across the three targets.

At C=8,192 there are 5,368,709,120 physical factor parameters per owner, 536,936,448 activation decoder parameters per owner, 352,706,560 unique dense-stage parameters, and 23,823,925,248 unique sparse-stage trainable parameters. Each frozen source has 8,030,261,248 parameters. One rank needs about 114.6 GB for resident source, trainable weights, gradients, Adam and the frozen bus before activations, the reference matrices (~3.5 GB on target ranks), communication and transient workspace. Sequential four-rank common-input broadcasts and output derivative reductions dominate communication; even one 2,048-anchor pool contains about 5.37 GB of distinct FP32 input-plus-output values across the 56 matrix coordinates before collective replication. Benchmark fused or chunked transfers without changing derivatives before selecting a batch execution implementation.

One full uncompressed recovery payload is about 296.4 GB and a model-only snapshot 100.9 GB. An atomic next-checkpoint write with one verified recovery in place needs about 592.7 GB before ledgers and filesystem safety reserves. The 1 TB project policy cannot accommodate this alongside current artifacts. Do not assume compression gains. A two-GPU mapping with two owners per device exceeds capacity before activations. Four B200s permit one owner per device with unmeasured headroom. Eight GPUs need a reviewed sharding or data-parallel strategy with a common pool sampler and exact resume; extra devices alone do not establish throughput or reduce storage needs.

| Anchors | Nominal compute at 600–1,200 anchors/s |
|---|---:|
| 10M | 2.3–4.6 hours |
| 50M | 11.6–23.1 hours |
| 100M | 23.1–46.3 hours |
| 500M | 115.7–231.5 hours |

The throughput range is planning sensitivity, not a Llama measurement. It excludes checkpointing, validation and queue time. Current proposed monitoring includes global and per-partition firing entropy, concentration, activation/internal FVU, each target's Delta-only and full error/cosine, frozen bus and native checksums, cross-owner support equality, throughput, available bytes, exact dedup/cursors and atomic checkpoint verification. Model-only snapshots remain non-resumable.

Run the non-submitting readiness audit with `python -m aspd.multimodel.cli.prepare_llama_four_em --config configs/multimodel/aspd_v3/llama_four_em_preparation.json --sources configs/multimodel/llama_four_em_screen.json`. The [Slurm template](../../../slurm/multimodel/llama_four_em_training.sbatch) fails closed; it cannot launch optimization. Its proposed 4-GPU shape needs the layer, corpus, Delta, storage, NCCL and authorization decisions before a training command is available.
