# Shared carry-operator transplantation

The later direct study uses the original causally validated nat_v1 M4
operators on these three saved weak checkpoints. [Original-donor results](../toy_direct_transplant_v1/REPORT.md)

## Result

The frozen static transplantation met the enhancement criterion in **0 of 3 lineages**. All three donors passed the matrix reconstruction and digit agreement checks. None passed the prespecified causal eligibility checks for the sender or connected scope. The held-out transplantation results therefore evaluate reference-nominated operator groups at their registered sites. They leave the effectiveness of a fully donor-validated mechanism unresolved.

Job `57613064` completed in 6 minutes 47 seconds on one B200 with exit code `0:0`. It trained exactly seeds 3001, 3002 and 3003 and saved all 113 sampled snapshots. [Run ledger](results/job-57613064/SLURM.tsv) · [Measurements](results/job-57613064/summary.json)

## Native checkpoint selection

The numbers in this table are discovery exact accuracies. Every selected weak checkpoint passed the preferred rule. Each strong checkpoint was the earliest one on its own trajectory to meet the recorded stopping condition.

| Seed | Weak step | Weak no carry | Weak carry | Strong step | Strong no carry | Strong carry |
|---|---:|---:|---:|---:|---:|---:|
| 3001 | 450 | 100.00% | 40.30% | 925 | 99.22% | 99.54% |
| 3002 | 500 | 96.48% | 44.99% | 1000 | 98.05% | 99.02% |
| 3003 | 450 | 99.22% | 33.53% | 900 | 98.44% | 99.48% |

[Training curves](results/job-57613064/learning_curves.pdf) · [Checkpoint receipts](results/job-57613064/raw/checkpoint_selections.json)

## Held-out direct transplantation

Each seed was evaluated on the same 14,336 held-out operand pairs, with 2,048 per cohort. Pooled carry metrics cover 12,288 pairs. Intervals describe paired exact-answer differences within a seed, in percentage points. The strong native references scored 99.10%, 98.67% and 99.28% on pooled carry for the three seeds.

| Seed | Scope | λ | Weak → transplant carry exact | Change [95% CI] | Corrected / corrupted | No-carry change |
|---|---|---:|---:|---:|---:|---:|
| 3001 | Connected | 0.25 | 39.62% → 39.88% | +0.26 [−0.08, +0.63] | 253 / 221 | −0.39 |
| 3002 | Sender | 0.25 | 46.79% → 45.17% | −1.63 [−1.94, −1.32] | 76 / 276 | −6.49 |
| 3003 | Sender | 0.25 | 35.28% → 33.99% | −1.29 [−1.63, −0.97] | 129 / 287 | −5.32 |

Seed 3001 showed a descriptive +1.32-point change on three-hop pairs [95% CI +0.63, +1.95]. Its pooled gain was smaller and compatible with zero. For seeds 3002 and 3003, every active discovery setting exceeded the no-carry tolerance. The preregistered fallback selected the highest carry setting and carried the discovery damage into confirmation as a candidate to measure. [Accuracy by λ](results/job-57613064/accuracy_by_strength.pdf) · [All cohort, digit, overflow and propagation measures](results/job-57613064/comparisons.csv)

Compared with matched random on pooled carry, the direct differences for seeds 3001, 3002 and 3003 were **+0.85**, **−1.66** and **−1.27** points. The three intervals exclude zero in their respective directions. Each reference-nominated arm outscored its local donor candidate, by +0.49, +4.34 and +1.03 points. That comparison describes these particular local directions. Every nonzero random slot norm matched within 1%. One local slot measurement in seed 3001 was outside tolerance. [Paired comparisons and norm audits](results/job-57613064/summary.json)

## Alignment follow-up and donor validation

The label-free alignment changed 11 of 11 selected matrix-token slots in seed 3001, 3 of 4 in seed 3002 and 4 of 4 in seed 3003. Held-out carry differences versus native weak were +0.15 [−0.17, +0.46], −0.07 [−0.25, +0.09] and −0.30 [−0.50, −0.09] points. Alignment reduced the no-carry loss to 0.00, −0.20 and −1.03 points. The smaller perturbation damage in seeds 3002 and 3003 gives limited evidence that the tested coordinate map affects the edit's behavior. No aligned arm met the enhancement criterion.

Matrix replacement agreed with 98.18%, 99.41% and 98.44% of the original donor digits. The receiver and relay individually passed their role tests in all three donors, under both gate schemes. The sender passed its local role test only in seed 3002. The required sender-to-receiver finite link failed for all three donors, which kept both candidate scopes ineligible. The experiment supports a role for operator choice in perturbation damage. It leaves transferable parameter-level carry knowledge and a general advantage of shared components unestablished. [Exact component IDs and physical slots](results/job-57613064/selected_components.csv) · [Finite-link receipts](results/job-57613064/summary.json)

## Evidence used to design the run

The archived nat_v1 M4 architecture is a two-layer, width-128 Llama-style transformer trained on five-digit addition. The original checkpoint passed the archived no-carry and long-propagation evaluations. The new seeds 3001, 3002 and 3003 use that architecture and its original training schedule. Early checkpoint selection now uses balanced exact-answer discovery cohorts and keeps optimizer snapshots at every observation. [Archived qualification](../../evaluations/minhdatle/toy_models/HANDOFF.md) · [Training protocol](PROTOCOL.md)

The previous amplification result gives a benchmark for perturbation damage. At the selected amplification dose, M6 dropped from 99.10% to 95.39% exact on held-out carry inputs, with 10 corrections and 466 corruptions. In this study, each edit adds a different model's operator contribution evaluated on the weak model's live projection input. [Amplification report](../toy_amplify_v1/REPORT.md)

The starting donor groups are exact physical coordinates from seed-2 M4 receipts for the incoming E1 carry sender, digit-5 propagation, L1 attention receiver and MLP relay. Existing seed-2 comparisons support local conditional carry roles across models. The new trajectories require fresh ablation, finite dependency and restoration checks. [Complex carry ladder](../toy_complex_v1/REPORT.md) · [Cross-model carry study](../toy_cross_model_v1/REPORT.md) · [Locked donor registry](PREFLIGHT.json)

## Gate and bias audit

The frozen encoder uses inputs from all ten seed-2 reference models. The late-model fitting utilities keep that reference set and fit only the added donors' readouts and rank-one factors. Recipient evaluation uses static support at predefined physical coordinates, so the weak forward uses only its input, its own weights and frozen donor operators.

The archive has one learned bias per fully reconstructed matrix. The faithfulness test includes it. The group transplant evaluates the original bias-free rank-one terms and leaves the bias in the native matrix output intact. When the optional affine alignment is eligible, its input-centering offset participates in the component read.

## Verification and remaining measurements

The CPU preflight verified the seed-2 dictionary digest, ten source model digests, archived tokenizer and training inputs, and exact native logits at λ=0 on historical M4. A bounded technical run attached a copy of historical M4's native weights as a late model, fit one update to each ASPD readout and rank-one optimizer, and executed finite perturbation hooks. The split preflight built 1,792 balanced monitor rows, 3,584 screen rows and 896 calibration rows.

While the Slurm job was still queued, the integer operand-key function was changed to equivalent elementwise multiplication and summation for CUDA compatibility. Slurm checked the updated source manifest at job start. The screening receipts verify λ=0 logits on all three new recipients. The final run matched native receipt hashes and the independent readback recounted 336 arm-by-cohort comparisons, six checkpoint receipts and six direct or aligned variants. [Executed source](results/job-57613064/COMMIT) · [Readback verification](results/job-57613064/VERIFICATION.json) · [Raw predictions and inputs](results/job-57613064/raw)

The Python suite passed 11 tests with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_toy_transplant.py tests/test_toy_amplify.py tests/test_toy_cross_model.py`. The final dashboard passed the Vite build, 79 frontend tests and Chrome checks at desktop and mobile widths. [Dashboard check](results/job-57613064/DASHBOARD_CHECK.json)

[Reproduction and export](REPRODUCE.md) · [Protocol](PROTOCOL.md)
