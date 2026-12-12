# Delta-ASPD · Gemma–Meditron

Delta-ASPD tests whether an explicit parameter-difference objective improves the approximation of Meditron minus Gemma while retaining the original ASPD reconstruction and gate health. The four matched continuations start from the qualified original Experiment D step-1,221 recovery checkpoint and add 1,221 optimizer updates each. The continuation comparison uses one seed. [Starting checkpoint and receipts](pilot_10m/README.md)

## Evidence at the start

Original Experiment D completed 10,002,432 unique aligned anchors. Its PRE and MID validation effective dictionary sizes were 2,335.34 and 1,828.41. On a separate diagnostic within the same validation pools, its $R_\Delta$ ranged from 109.93 to 138.26 across the two domains and banks. The native delta-energy denominator was the measured squared norm of the native parameter difference on common Gemma inputs. The zero-difference predictor has $R_\Delta=1$ because its squared error equals that denominator. The historical diagnostic used 260 sampled anchors and is a starting-point measurement. DA0 is the matched continuation evaluated at step 2,442. [Raw Experiment D validation](pilot_10m/validation_1221.json.gz)

## Formulation

For $j=(\ell,m)$, $P_{j,i}^{(n)}=u_{j,i}^{(n)}(v_{j,i}^{(n)})^\top$. Define
$\Delta W_j=W_j^{(M)}-W_j^{(G)}$ and
$\Delta P_{j,i}=P_{j,i}^{(M)}-P_{j,i}^{(G)}$.
The sign convention is Meditron minus Gemma in both quantities. Let $\mathcal J_p^+$ contain the matrix coordinates in bank $p$ with calibrated delta energy above the numerical floor. For each accepted anchor $\alpha$,

$$
d_{j,\alpha} = \Delta W_j x_{j,\alpha}^{(G)},\qquad
\widehat d_{j,\alpha} =
\sum_{i\in\mathcal I_*} g_{p(j),\alpha,i}\Delta P_{j,i}x_{j,\alpha}^{(G)}.
$$

$$
s_j^2=\frac{1}{|\mathcal A_{\rm cal}|}
\sum_{\alpha\in\mathcal A_{\rm cal}} \|d_{j,\alpha}\|_2^2,
\qquad
\mathcal L_\Delta=\frac12\sum_{p\in\{\mathrm{PRE},\mathrm{MID}\}}
\frac{1}{|\mathcal J_p^+|}
\sum_{j\in\mathcal J_p^+}
\mathbb E_\alpha
\frac{\|\widehat d_{j,\alpha}-d_{j,\alpha}\|_2^2}{s_j^2+10^{-12}}.
$$

Matrices with $s_j^2\le 10^{-12}$ are excluded from this training term and remain visible in the calibration record. The floor is absolute in squared native output units. Both banks require at least one resolved matrix. Primary held-out metrics retain raw error and energy sums, including matrices with unresolved normalized ratios. The precision preflight compares 16 evenly spaced rows of each native weight-difference action with FP64, with TF32 disabled and tolerance $10^{-7}+2\times10^{-4}\|d_{\mathrm{FP64}}\|_2$ in vector norm.

$$
\mathcal L_{\rm Delta\text{-}ASPD}
=\mathcal L_{\rm internal}+\mathcal L_{\rm activation}
+\lambda_{\rm AuxK}\mathcal L_{\rm AuxK}+\lambda_\Delta\mathcal L_\Delta.
$$

The binary support used by the delta term is detached. Activation and AuxK continue to supply encoder gradients through their original routes. Delta gradients update both owners’ physical factors. For each matrix the owners share a common input and compute the signed prediction $z_n=\pm\widehat W_j^{(n)}x^{(G)}$. The collective adds detached $z_G,z_M$, then each rank adds its own $z_n-\operatorname{stopgrad}(z_n)$. The forward result is the joint prediction and its backward derivative on rank $n$ is that of the local signed write. Both ranks incorporate the same loss coefficient into their local factor gradients. Reports count the joint scalar once.

Calibrate the native scales on two existing validation pools. Use the last of those pools to measure the original internal and all-component delta factor gradients, including both owners. Freeze $\lambda_\Delta=0.10\|\nabla\mathcal L_{\rm internal}\|_2/\|\nabla\mathcal L_\Delta\|_2$ across DA1–DA3. Partitioned arms can have a different realized gradient fraction. The measurement records the loss and gradient moments by physical matrix and bank. [Calibration implementation](../../../../aspd/multimodel/cli/delta_aspd_preflight.py)

## Paper-to-ASPD mapping and controls

| Technique | Delta-Crosscoder | Delta-ASPD decision |
|---|---|---|
| Delta loss | Difference between corresponding activations | Difference of physical parameter operators applied to a common input |
| Dictionary partition | Partition of shared and difference latents | Fixed physical indices within each bank, 6,144 Shared and 2,048 Delta |
| Dual-K | Independent sparse competition in both groups | Complete-bank z-score and ReLU followed by independent pool-wide 24/8 selection in DA3 |
| Data | Paper-specific training recipe | Original Experiment D ordered 90/10 general/medical stream |

Indices are chosen once per bank using clean validation firing counts and physical contribution mass from both owners. Within frequency strata, contribution-ordered quartets allocate one physical index to Delta. Both groups participate in ordinary reconstruction. DA2 uses global K=32. DA3 scatters each independently selected gate back to its original physical index. AuxK retains the global budget and reports group allocation on diagnostic steps. A group whose positive scores do not fill the budget records the actual positive count. Partition-specific firing statistics and threshold EMAs are checkpointed or reconstructed from the frozen identity and statistics. The baseline bank checks remain in effect. [Delta-Crosscoder](https://arxiv.org/html/2603.04426#S3.SS3) · [Prior reproduction](../delta_crosscoder_phase1_report.md)

The existing Gemma checkpoints, physical registry, 112 targets, L9–L16 residual capture sites, original PRE and MID assignments, optimizer, full-only activation reconstruction and 90/10 corpus are inherited from Experiment D. No parameter difference matrices per learned feature are materialized. The source weight delta is formed in FP32 before applying it to common inputs. Sparse reconstruction uses each owner's local original factor rows. [Design](../../../../configs/multimodel/aspd_v3/experiment_d_delta_aspd.yaml) · [Core operators](../../../../aspd/multimodel/v3/delta_aspd.py)

## Matched evaluation and decision

Use four fixed test pools, disjoint by document from validation calibration, with native Gemma and native Meditron input references evaluated separately. Retain absolute squared error, delta norm, paired document-level uncertainty, cosine and $R_\Delta$. Compare Shared, Delta and full reconstructions, including the Shared/Delta cross term. Evaluate the zero predictor and randomized truncated SVD at ranks 32 and 64 on the same matrix inputs. The two ranks compare the active-index budget and the maximum rank when each index contributes one rank-one operator from each owner. For ordinary ASPD measure activation and internal FVU and fixed-support native replay on exact aligned token coordinates.

For a reconstruction gain, require at least a 5% reduction in aggregate full-dictionary $R_\Delta$ relative to DA0 and at least 0.01 improvement in cosine in both domains and with both references. Require a paired document-bootstrap 95% interval below zero for the $R_\Delta$ difference. Ordinary PRE and MID activation and internal FVU must remain within +0.05 absolute of DA0 and pass the original health checks. Report proximity to $R_\Delta=1$ separately. These rules were fixed before opening comparative test pools. [Evaluator](../../../../aspd/multimodel/cli/delta_aspd_evaluate.py) · [Paired summaries](../../../../aspd/multimodel/cli/delta_aspd_compare.py)

Interpretability and causal specificity require separate measured evidence. The transfer primitive adds or subtracts $\Delta P_{j,i}x$ at the physical projection and preserves its native remainder. A future matched test pairs forward transfer, reverse transfer and selective restoration with active random and norm-matched controls on independent medical and nonmedical questions. Compare interpretation and selectivity against the pinned public L16 Crosscoders only after resolving source revisions and L16 capture equivalence. Their activation reconstruction metrics answer a different question from parameter-output $R_\Delta$. [Published L16 manifests and known gaps](README.md#external-crosscoder-comparison)

## Measured corpus replay

CPU job **55434237** completed in 17m51s. It replayed the original 1,221 ordered step certificates exactly and produced the same sequence contract for all four arms through step 2,442. The complete schedule contains 20,004,864 unique accepted anchors, comprising 18,004,378 general and 2,000,486 medical anchors. The continuation contributes 10,002,432 anchors. No documents or sources were regenerated. [Exact step digests and source manifest hashes](delta_aspd_alignment.json) · [Slurm accounting](delta_aspd_slurm.tsv)

## Measured calibration

Slurm job **55434590** evaluated two natural validation pools with 4,096 unique aligned anchors from 13 documents. Both pools contained general and medical material. The model-owned checkpoint loaded on both B200s and the native FP32–FP64 check passed for all 56 paired physical coordinates. The smallest calibrated energy was 0.0009462 and the largest was 1.42667. All were above the preregistered floor. The largest FP64 check error was 0.197% of its allowed tolerance at L16 Down.

| Readout | PRE | MID | Joint |
|---|---:|---:|---:|
| Unweighted delta loss, last calibration pool | 181.04 | 106.50 | 143.77 |
| Original internal factor gradient norm | 0.008385 | 0.012763 | 0.015271 |
| Delta factor gradient norm | 79.161 | 55.503 | 96.680 |
| Gradient cosine | −0.00094 | −0.00105 | −0.00093 |

The joint original internal loss was 0.5630. The resulting frozen coefficient is **$\lambda_\Delta=1.5795518531656513\times10^{-5}$**. This places the weighted all-component delta gradient at 10% of the internal gradient norm on the calibration pool. The nearly zero gradient cosine describes these first-order directions on one pool. It does not establish compatibility over training. DA2 and DA3 use the same calibrated partition per bank. At the starting checkpoint the designated Delta indices received 26.37% of PRE and 25.86% of MID positive firings under global K=32. They accounted for 32.45% of PRE and 28.05% of MID measured absolute physical contribution mass. These are pre-intervention partition measurements.

Each B200 had 191.50 GB capacity, 36.02 GB peak allocated memory and 37.46 GB peak reserved. This was a calibration-only forward/backward measurement without Adam state or a checkpoint write. [Raw calibration including both partitions and per-target gradients](delta_aspd_calibration.json) · [Executed source checksums](delta_aspd_calibration_source.sha256)

## Storage admission

The audited project usage was 1,452,719,583,232 B, against a 1,600,000,000,000 B Delta-ASPD ceiling. The filesystem had 403,847,999,488 B free and the inherited checkpoint reserve is 214,748,364,800 B. These are decimal GB in the table. The projection includes one recovery slot and one staging slot for the active arm, the live ledger and staging allowance. Completed arms retain their complete checkpoints and ledgers. The original D checkpoint consumes baseline space and receives no credit as a replaceable slot.

| Scope | Peak project GB | Shortfall to ceiling GB | Shortfall to filesystem reserve GB |
|---|---:|---:|---:|
| Four-update recovery preflight | 1,668.13 | 68.13 | 26.31 |
| One 1,221-update arm | 1,671.42 | 71.42 | 29.60 |
| DA0 and DA1 with both final checkpoints retained | 1,769.25 | 169.25 | 127.43 |
| Four arms with all final checkpoints retained | 1,964.91 | 364.91 | 323.09 |

The four-arm projection excludes separately retained engineering-preflight checkpoint directories. Initial and per-write admission recompute actual usage. Project quota and filesystem reserve each have to pass. No existing checkpoints were deleted and no storage exception was inherited from a different Experiment D run. The present result is a blocked optimization preflight and no submitted training arms. [Admission and storage implementation](../../../../aspd/multimodel/v3/delta_aspd_training.py)

## Run and reproduce

- CPU corpus replay certifies the original 1,221 step digests and the next 1,221 training steps. The full-corpus source manifest has SHA-256 `ba50d871dd3de46f013c8eb08fb5cd61976b9ee4729f5eacecb76c139bf7ec0d`. The replay writes only a separate certificate. [CPU launcher](../../../../slurm/multimodel/delta_aspd_corpus.sbatch)
- The 2×B200 calibration reads the original D checkpoint and frozen source weights, runs forward and backward on validation data and writes no checkpoint or optimizer update. [Calibration launcher](../../../../slurm/multimodel/delta_aspd_preflight.sbatch)
- When current storage and all hashed stage evidence qualify, run `sbatch slurm/multimodel/delta_aspd_train.sbatch <reviewed-sha> <preflight|pilot> <arm> <starting-checkpoint> <evidence-json> <authorization-json>`. The preflight tests exact next-update recovery through cumulative step 1,225. Comparative runs all start again from step 1,221. The training launcher checks evidence and storage before invoking CUDA. [Training launcher](../../../../slurm/multimodel/delta_aspd_train.sbatch)
- The four matched held-out measurements can be run with `sbatch slurm/multimodel/delta_aspd_evaluate.sbatch <reviewed-sha> <evidence-json> <training-report> <output>`. The comparison CLI accepts one `--receipt ARM JSON` argument per completed arm. [Evaluation launcher](../../../../slurm/multimodel/delta_aspd_evaluate.sbatch)

## Engineering verification

- The CPU regression command used `GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python -m pytest -q tests/test_multimodel_delta_aspd.py tests/test_multimodel_experiment_d.py tests/test_multimodel_v3_main.py --tb=short`. It recorded 34 passes and one failure in the legacy v3 existence check for a historical preflight receipt. The same single check failed on the original Experiment D worktree because the receipt already exists. Delta-ASPD and Experiment D tests passed.
- The two-rank Gloo tests compare loss, reconstructed outputs and gradients with a direct FP64 rank-one operator reference with relative tolerance `1e-6` and absolute tolerance `5e-7`. Both all-component and Delta-only tests passed. The restricted gradient test checks exact zeros in Shared factor gradients and confirms that the binary support does not acquire gradients.
- Ruff, shell syntax and `git diff --check` passed. Workbench tests recorded 85 passes and the production build passed with the repository's bundle size warnings. The built Experiment D route passed headless Chromium checks at desktop and mobile widths under dark system preference, with a white surface, black text, four arm rows and zero browser exceptions.
- Real B200 optimization, exact GPU next-update replay, training throughput, the four comparative trajectories and all semantic or causal results remain pending. The original D training throughput, checkpoint and held-out evidence belong to the starting configuration.
