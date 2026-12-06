# Experiment A · Layer functional coherence

[Download and inspect the measured canary tables](aspd_v31_layer_functional_coherence_assets/README.md)

## Question and checkpoint

This evaluation tests whether the frozen Multimodel ASPD encoder's shared gate scores depend predominantly on one layer input. It uses step 61,036 after 500,006,912 training exposures. The manifest SHA-256 is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The models are Gemma 2 2B IT, SmolLM2 1.7B Instruct, and Granite 3.3 2B Instruct. Their selected native layers are 9–16, 8–15, and 16–23 respectively, with zero-based numbering. PRE and MID each use 8,192 gate instances and the original full-pool BatchTopK at K = 32 with 2,048 aligned anchors.

The formulation follows [ASPD formulation](../multimodel_aspd_formulation.tex) and the [formulation-to-code map](../posthoc_formulation_map.md). The relative comparison adapts Eq. 5 of [fmxcoders](https://arxiv.org/html/2605.09438v1#S4.SS2.SSS2). The paper's metric uses relative change in latent activation. This experiment uses absolute z-score logit sensitivity as its primary estimand and reports the paper-style relative change in the continuous sparse code separately. These measure different stages of the ASPD gate.

## Formulation and implementation

At canonical anchor $\alpha$, write the frozen residual captured for model $n$, layer $\ell$, and site $p$ as $h_{\ell,p,t^{(n)}(\alpha)}^{(n)}$. The clean local input and intervened input are

$$
r_{p,\alpha}^{(n)}=\operatorname{Concat}_{\ell\in\mathcal L^{(n)}}h_{\ell,p,t^{(n)}(\alpha)}^{(n)},
\qquad
\widetilde r_{p,\alpha}^{(n)}=
\operatorname{Concat}_{\ell\in\mathcal L^{(n)}}\!
  \left(M_\ell^{(n)}h_{\ell,p,t^{(n)}(\alpha)}^{(n)}\right).
$$

Exactly one model-layer input is set to zero in one bank for each intervention. In the mean-replacement diagnostic that input is set to its calibration mean at the same site. The local module receives the edited residual tuple, calls the original concatenation and learned packer, and recomputes its intra-model mixer. The other two already computed local outputs are reused. The original shared encoder adds its model identity and separator tokens, applies its cross-model mix, and reads raw projection logits $a$, per-anchor feature-axis z-score logits $\widetilde a$, and ReLU scores. It then runs the frozen three-model full-pool BatchTopK. We retain $g^s$ and derive $g=\mathbf 1[g^s>0]$. The native activation inputs, all matrix inputs and outputs, reconstruction targets, and parameters are the clean frozen tensors. Gate statistics and dead-feature counters are checked for equality around the assay.

For $\mathcal A_{p,i}=\{\alpha: g_{p,\alpha,i}=1\}$, the primary sensitivity is

$$
S_{p,i}^{(n,\ell)}=
\frac{\sum_{\alpha\in\mathcal A_{p,i}}
  |\widetilde a_{p,\alpha,i}-\widetilde a_{p,\alpha,i}^{(-n,\ell)}|}
 {|\mathcal A_{p,i}|}.
$$

We report $c=\sum S/\max S$ within each model and across all 24 layer inputs. Coherence is undefined for unobserved gates or a maximum sensitivity at or below 10 times the clean repeat precision floor, with a baseline floor of $10^{-7}$. Count 1–19 is explicitly marked low support. The full observed distribution and a descriptive distribution restricted to at least 20 firings keep their separate denominators. These ratios quantify concentration in this assay. They do not count the layers that implement a native computation.

The raw artifacts record signed masked-minus-clean and absolute differences over both all valid anchors and clean-active anchors for all four continuous readouts. For normalization diagnostics we retain $\Delta a/\sqrt{\operatorname{Var}_i(a)+\epsilon_z}$ against the clean normalization scale and the residual change in $\Delta\widetilde a$ after subtracting that term. The residual includes the change in location and scale and native arithmetic rounding. The relative diagnostic is $|g^s_\text{mask}-g^s_\text{clean}|/(|g^s_\text{clean}|+10^{-8})$. We report it on clean-active anchors and all anchors. The latter is sensitive to clean zeros and should be inspected alongside activation counts. A single-anchor diagnostic uses full identical encoder geometry, reinserts only the edited anchor row into clean companion scores, and then reranks with the original full-pool BatchTopK. Evaluating the edited score against the clean pool's minimum selected score isolates threshold crossings. Threshold ties are recorded separately.

Activation FVU uses the checkpoint's original full-dictionary activation decoder, trained target normalization, and continuous $g^s$. Internal matrix FVU uses the original rank-one matrix reconstruction with binary $g$. Native bias remains included. Decoder and FVU arithmetic are FP32 using the same CSR method for clean and masked arms. Per-target masked-minus-clean FVU uses the original same-pool variance denominator. Model and layer summaries group the actual physical target IDs. Physical contribution strata use the pooled mean over clean-active occurrences of $|e_{j,\alpha,i}^{(n)}|\|u_{j,i}^{(n)}\|_2/\sigma_j^{(n)}$, averaging matrices controlled by that bank, with $\sigma_j^{(n)}$ estimated from that clean pool's target variation. This diagnostic is separate from the archived post-hoc normalization. Document bootstrap resamples exact document IDs including any document spanning multiple pools and preserves the already-measured companion competition. Reconstruction uncertainty uses additive document contributions to the pool-normalized difference. It is conditional on the observed pool assignments.

## Frozen evaluation lanes

- Canary pools 512–513 and calibration pools 516–517 come from the sealed natural validation background archive `b83d21e7cbdc2fd666bfbf61e469152e3ab72a871e61224172734492e3e96fa1`. Each has 2,048 anchors. The two groups have disjoint document IDs.
- The pilot requests the first 32 complete pools of the historical 50-pool Natural Validation importance stream, distinct from canary and calibration. The preparation recipe independently replays the frozen first Pile shard prefix through the three cached tokenizers. The source URL, dataset revision, input bytes, checkpoint and output hashes are in the pool manifest. Recent confirmation and prospective transfer cohorts are outside this recipe.
- Zero replacement covers all 24 conditions per bank. Mean replacement tests the first and last selected layer of each model on the first two pools of each lane. A single-anchor diagnostic covers all 24 layers on a fixed hashed anchor in each of those two pools.
- Native captures and readout inputs stay fixed within a pool. All-ones parity checks the original checkpoint backend entry point. Repeated clean and masked forwards use the same shapes and bank. The canary also compares BF16-autocast and separately widened FP32 encoder arithmetic on the same captured residuals. The diagnostic midpoint per model, bank, and canary pool must show at least 75% of clean-active effects exceeding 10× absolute precision disagreement and 80% sign agreement. The pilot launcher requires a passing canary with matching configuration and document-disjoint pools.

Exact-checkpoint intruder and common-rule balanced-accuracy evidence is imported by bank and gate ID. The former is marked unvalidated because its judge failed the position-bias diagnostic. The latter is a small previously scored, nonhuman held-out rule assay. No judge is rerun and no held-out texts from that assay are exported. The analysis reports unadjusted Spearman and residualized rank association conditional on firing frequency and contribution for compatible scores. The existing intervention-case inventories have selection and coverage differences and do not define a comparable negative mechanistic-evidence sample.

## Execution and evidence status

Slurm canary `54455142` completed on one B200 and four CPUs in 4 min 34 s with exit `0:0`. The two measured passes took 13.84 s and 12.94 s after initialization and calibration. Peak reserved GPU memory was 68.56 GB (63.85 GiB). Slurm batch MaxRSS was 4,861,252 KiB and the configured host allocation was 32 GiB. The raw assay occupied about 94 MiB on the filesystem. The measurement seal is `d8811df26148047d4f03a24b80534df13fd02c97b1d23aedc8d8b059a244673b`.

**Scientific decision: precision NO-GO.** All-ones clean support parity, exact same-geometry repeated support, retained 65,536 selected entries per bank and pool, fixed targets and unchanged gate counters passed. All 48 bank-specific zero interventions were measured in each pool, together with 12 mean and 48 isolated-anchor diagnostics. On the 12 prescribed midpoint model-bank-pool comparisons, 82.3–84.7% of clean-active effects agreed in sign between the original BF16 autocast encoder and the FP32 reference. Only 11.2–13.3% exceeded 10× the cross-precision effect disagreement, below the frozen 75% requirement. The 99th percentile of the absolute clean-active effect disagreement across these comparisons was 0.00246–0.00296 standardized logit units. The median per-gate maximum sensitivity in the BF16 canary was about 0.0044 in both banks. Differences at this scale make population-level concentration estimates sensitive to arithmetic. Exact clean replay alone does not resolve this concern.

### Descriptive results from 4,096 aligned anchors and 14 documents

| Canary readout | PRE | MID |
|---|---:|---:|
| Observed gates above clean repeat floor | 7,455 / 8,192 | 7,420 / 8,192 |
| Fewer than 20 clean firings among observed gates | 5,347 | 5,298 |
| Global coherence, mean / median | 11.174 / 11.212 | 11.439 / 11.469 |
| Global coherence 5th / 95th percentile | 5.514 / 16.641 | 5.973 / 16.880 |
| Global coherence ≤ 2 among observed | 1 / 7,455 | 0 / 7,420 |
| Global median on at least 20 clean firings | 13.542 | 13.777 |
| Within-model median, Gemma / SmolLM2 / Granite | 4.936 / 4.821 / 5.324 | 4.993 / 4.885 / 5.307 |
| Median of maximum per-layer primary absolute sensitivity | 0.00445 | 0.00442 |
| Median of maximum per-layer relative sparse-code change on clean support | 0.297 | 0.296 |
| Mean whole-pool support Jaccard across masks | 0.837 | 0.833 |
| Other-model mean activation / internal $\Delta$FVU | +0.00406 / +0.00317 | +0.00427 / +0.00313 |

These are BF16 canary measurements. They do not establish layer dominance or its prevalence in held-out natural text. The document bootstrap resampled 14 documents with replacement 200 times, recalculating gate eligibility from the resampled support. Its 95% intervals for global median are [10.367, 11.038] and [10.535, 11.248]. Resampling changes the low-support gate population, which shifts that statistic. These intervals quantify an exploratory document resampling on the same pools and do not incorporate the BF16/FP32 discrepancy. The summary records all five quantiles, cross-layer sensitivity mass, and separate frequency and physical-contribution strata.

By mean absolute sensitivity and by frequency of the largest shift, **SmolLM2 L8** led both banks in the descriptive run. It was the largest shift for 1,883 PRE and 1,493 MID gates under the deterministic layer order for exact ties. Gemma L16 was next with 1,377 and 1,321 gates. Typical effects created smaller shifts in other models' reconstruction than in the masked layer. One prominent exception merits preserving as a canary observation. Masking SmolLM2 L8 MID shifted Gemma L9 O-projection internal FVU from 0.4762 to 0.6564 in pool 512 and from 0.4704 to 0.5962 in pool 513. The mean increase was 0.1530, with a descriptive document-bootstrap interval [0.0656, 0.2473]. The mean-replacement arms increased this same target's FVU by 0.1733 and 0.1203. On the six layer masks evaluated by both replacements per bank and pool, mean versus zero Jaccard was 0.818 versus 0.821 for PRE and 0.817 versus 0.819 for MID. These controls reduce the plausibility of a pure zero-replacement explanation for the outlier, while leaving its cross-precision and population robustness unresolved.

The readout at an independently selected isolated anchor had support Jaccard from 0.717 to 0.971 in PRE and 0.689 to 0.940 in MID. The corresponding full-pool Jaccard was at least 0.9997 because only one anchor's encoder scores were edited. This contrast reports the two denominators explicitly.

There were 200 compatible gate-level intruder records and 160 compatible common-rule accuracy records. For gates observed in the canary, common-rule partial Spearman coefficients after controlling ranks of frequency and contribution were +0.034 (78 PRE) and −0.016 (77 MID). Unvalidated intruder partial coefficients were −0.093 (89 PRE) and −0.022 (93 MID). These associations give no reliable evidence that higher coherence improves interpretability. There is a concrete canary example of joint-encoder dependence across models. The present run does not give sufficient empirical evidence to introduce layer masking during training.

The original 32-pool pilot cohort is prepared and sealed with 65,536 distinct anchors and 209 independent documents. It has no document overlap with calibration or canary. A segmented repeat of pool preparation reproduced the first 26 gzip files byte-for-byte. The pilot pool seal is `a91578e69b03a12bf230c8e5f522d967fb76c32711ed46f1a8f8903d99ffdf82`. The pilot was not submitted because the precision gate failed.

The summary and Workbench release are produced from the sealed raw pool outputs.

```bash
python -m aspd.multimodel.cli.report_aspd_layer_coherence \
  --config configs/multimodel/aspd_v3/layer_coherence_v1.yaml \
  --run <sealed-raw-run> --evidence <joined-score-ledger> --output <new-release>
```

The Workbench uses `?view=layer-coherence` and expects the release under `layer-coherence/` at the static site root. It distinguishes absent release data, unobserved gate rows, below-resolution coherence, and retained signed readouts. The canary and pilot are labeled as different cohorts.

The verified local release is `.codex_runtime/layer-coherence-workbench-v2/`. Chromium loaded the measured two-pool release, verified the precision decision, switched banks, selected a measured gate and layer, and checked the canonical context marker and FVU display. The data and browser verification are under `.codex_runtime/layer-coherence-a-v1-t1VAQN/`. Its Workbench data seal is `29a89d2b08f1fb9f12ff7a72f8b938c9a6980aad5511d87d1fe97d086abb80e1`.

Local regression command `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. ../../.venv/bin/python -m pytest -q tests/test_layer_functional_coherence.py` returned five passes. The focused tests cover premix masking, encoder parity, one-anchor pool competition, document resampling, CSR versus dense reconstruction, and sealed aggregation. Production TypeScript and Vite checks and the Slurm shell syntax check passed.
