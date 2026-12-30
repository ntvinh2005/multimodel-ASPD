# Shared carry-operator transplantation

## Current status

The implementation is ready for the first authorized GPU run. New native trajectories, fitted donor factors and held-out transplantation results are pending. The CPU preflight uses historical weights and checks software behavior. It does not measure enhancement in an undertrained model.

## Evidence used to design the run

The archived nat_v1 M4 architecture is a two-layer, width-128 Llama-style transformer trained on five-digit addition. The original checkpoint passed the archived no-carry and long-propagation evaluations. The new seeds 3001, 3002 and 3003 use that architecture and its original training schedule. Early checkpoint selection now uses balanced exact-answer discovery cohorts and keeps optimizer snapshots at every observation. [Archived qualification](../../evaluations/minhdatle/toy_models/HANDOFF.md) · [Training protocol](PROTOCOL.md)

The previous amplification result gives a benchmark for perturbation damage. At the selected amplification dose, M6 dropped from 99.10% to 95.39% exact on held-out carry inputs, with 10 corrections and 466 corruptions. In this study, each edit adds a different model's operator contribution evaluated on the weak model's live projection input. [Amplification report](../toy_amplify_v1/REPORT.md)

The starting donor groups are exact physical coordinates from seed-2 M4 receipts for the incoming E1 carry sender, digit-5 propagation, L1 attention receiver and MLP relay. Existing seed-2 comparisons support local conditional carry roles across models. The new trajectories require fresh ablation, finite dependency and restoration checks. [Complex carry ladder](../toy_complex_v1/REPORT.md) · [Cross-model carry study](../toy_cross_model_v1/REPORT.md) · [Locked donor registry](PREFLIGHT.json)

## Gate and bias audit

The frozen encoder uses inputs from all ten seed-2 reference models. The late-model fitting utilities keep that reference set and fit only the added donors' readouts and rank-one factors. Recipient evaluation uses static support at predefined physical coordinates, so the weak forward uses only its input, its own weights and frozen donor operators.

The archive has one learned bias per fully reconstructed matrix. The faithfulness test includes it. The group transplant evaluates the original bias-free rank-one terms and leaves the bias in the native matrix output intact. When the optional affine alignment is eligible, its input-centering offset participates in the component read.

## Verification and remaining measurements

The CPU preflight verified the seed-2 dictionary digest, ten source model digests, archived tokenizer and training inputs, and exact native logits at λ=0 on historical M4. A bounded technical run attached a copy of historical M4's native weights as a late model, fit one update to each ASPD readout and rank-one optimizer, and executed finite perturbation hooks. This exercised the production interfaces without training another native trajectory. The split preflight built 1,792 balanced monitor rows, 3,584 screen rows and 896 calibration rows. A separate sampler test produced 14,336 rows with both operand orders in the held-out partition.

The Python suite passed 11 tests with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_toy_transplant.py tests/test_toy_amplify.py tests/test_toy_cross_model.py`. TypeScript and Vite built successfully. All 79 dashboard tests passed with `npm test`. Chrome opened the production `/?toy-completion` route at desktop and mobile widths. Exporting the pending package produced three seed records with empty measurement series.

The first GPU run requires separate Slurm authorization under the repository's AGENTS.md. It will produce checkpoint curves, donor faithfulness and causal validation, and the frozen direct and aligned confirmation comparisons. The experiment remains open on all three research questions, including whether the shared group improves native accuracy, beats the matched random group or demonstrates transferable parameter-level knowledge.

[Reproduction and export](REPRODUCE.md) · [Protocol](PROTOCOL.md)
