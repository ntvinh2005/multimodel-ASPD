# Experiment B · Historical-protocol Intruder comparison

Status: **Completed exploratory historical comparison.** The original job `54575070` extracted the common held-out document stream and scored 199 gates. A truncated JSON response left one gate incomplete. Recovery job `54584179` verified and reused the 199 complete scores and finished the remaining gate using the original local judge protocol. The combined method used 25m09s of B200 allocation. [Raw accounting](aspd_v31_layer_masking_b_assets/intruder/slurm-accounting.psv)

| Intruder score | Historical unmasked step 13,000 | B1 step 12,208 | Difference |
| --- | ---: | ---: | ---: |
| Pooled, 2,000 trials per arm | 37.45% | 37.40% | −0.05 pp |
| PRE, 112 gates per arm | 36.88% | 39.73% | +2.86 pp |
| MID, 88 gates per arm | 38.18% | 34.43% | −3.75 pp |
| Equal-bank macro | 37.53% | 37.08% | −0.45 pp |

The pooled score is effectively unchanged in this diagnostic. The descriptive gate-bootstrap intervals are 34.60%–40.40% for the historical run and 34.65%–40.20% for B1. The B1 judge chose position 2 in 860 trials and position 1 in 75. The historical judge chose them in 803 and 79 trials, respectively. The comparison leaves the semantic interpretability hypothesis unresolved. [Machine-readable comparison](aspd_v31_layer_masking_b_assets/intruder/comparison.json) · [Artifact checksums](aspd_v31_layer_masking_b_assets/intruder/SHA256SUMS)

## Comparator and scope

The prior three-model paper Intruder run used the unmasked v3.1 checkpoint at step 13,000 and 106,496,000 accepted training exposures. Its extraction was job 50776182 and its completed judge result was job 50781133. The archived pooled score is **37.45%**, with **36.88% PRE** over 112 gates and **38.18% MID** over 88 gates. The equal-bank macro is **37.53%**. The historical 100,007,936-exposure record used in the B1 training report contains reconstruction and gate diagnostics. At that exact budget there are no saved semantic scores in the audited archive, and the B0 weights are unavailable there. [B1 training and exact-budget B0 diagnostics](aspd_v31_layer_masking_b.md)

B1 uses its sealed step-12,208 weights at 100,007,936 training exposures. The evaluation configuration differs from the original in the checkpoint step, training exposure count and checkpoint manifest digest. Every extraction and scoring setting is retained. This includes 100,352 test anchors in 49 natural joint pools, separate PRE/MID scores, Gemma display tokens with 20 tokens per side, up to 400 natural firing contexts per sampled gate, five-context eligibility, a seed-0 uniform sample of 200 eligible gates, and ten trials per gate. Each trial uses four real contexts, one density-matched donor within the original tolerance of 0.05, and the original random position. The unquantized local Llama 3.3 70B judge uses the same model revision, scoring implementation, prompting and concurrency. [Original configuration](../../../configs/multimodel/aspd_v3/main500m_step13000_paper_intruder_v1.yaml) · [B1 configuration](../../../configs/multimodel/aspd_v3/layer_masking_b1_100m_paper_intruder_v1.yaml)

The launcher verifies the two sealed historical run manifests and the archived scores. It checks the test source, tokenizer and alignment fingerprints before judging B1 and requires the ordered document ledgers of the two extraction passes to match the historical extraction. Sampling is applied to each checkpoint's own eligible gate population, as in the historical protocol. Gate-ID overlap is descriptive. Score reporting includes the pooled aggregate, each bank, the equal-bank macro, sampling intervals and the original response-position audit. The sampling intervals resample gates and quantify that source of uncertainty.

The historical judge selected answer position 2 on 803 of 2,000 trials and position 1 on 79. Its position-specific accuracy spans 11.9% to 58.7%. A higher B1 score would support a higher score under this specific diagnostic. Interpretability improvement remains a separate claim that requires a valid evaluator and matched training comparison.

## Execution and reproducibility

The combined Slurm launcher prepares a fresh result namespace, checks storage and checkpoint provenance, extracts with the original single-B200 colocation implementation, and judges using the pinned local snapshot. It records the extraction and judge seals and writes the comparative result with the historical and new position audits. The historical extraction and judge artifacts are read-only. [Slurm template](../../../slurm/multimodel/aspd_v31_b1_100m_paper_intruder.sbatch)

The focused CPU suite passed 39 tests using `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_multimodel_v3_paper_intruder.py tests/test_intruder_db.py`. The archive audit recovered both historical seals and 30,186 matching ordered document records across its two passes. The frozen B1 checkpoint inputs and manifest passed static validation.
