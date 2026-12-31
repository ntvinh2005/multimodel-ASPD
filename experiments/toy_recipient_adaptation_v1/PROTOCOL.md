# Frozen-dictionary adaptation for weak seed 3003

## Recipient fit and causal audit

Attach the exact seed-3003 weak transformer to the original nat_v1 seed-2
encoder's **output**. Its source registry stays M1–M10. Use original
pipeline activation targets, four-site normalization, decoder FVU,
matrix-output FVU, unit-direction rank-one factors, reconstruction biases,
Adam, and the original late-fit learning-rate schedule. Reuse the last
study's 768 decoder and 2,400 component steps with 128 sequences per
step. The CPU adaptation uses 24 fixed, freshly drawn discovery batches
that are replayed in seeded permutations. Cache the exact continuous
encoder codes and native targets once. Component fitting uses their
original binary support. Replay of finite cached batches replaces fresh
online draws for speed. No target outputs, correctness, or intervention
effects enter the fit. Refit neither the ten model weights, the original
operator bank and decoders, nor any encoder parameter, buffer or threshold.

Fit all recipient matrices to audit reconstruction. For intervention
analysis, map only the 54 original M4 occurrences by site, layer, matrix,
ID and token. Audit reconstruction on 256 fresh validation rows, using
frozen reference support computed offline before weak-only intervention
evaluation. Report activation and matrix FVU, and exact/digit agreement
and arithmetic accuracy after selected and full matrix replacement.
Preserve the earlier archive's selected-matrix agreement bar of ≥95%
digits and maximum selected matrix FVU of 0.25. Use the existing bounded
role and finite-edge checks on 32 balanced tuples from the previous
verification, separate from new discovery and confirmation. Audit the
gated and static versions in Phase 1 using precomputed support. Report
inactive patterns and failures.

The frozen encoder reads all ten source models and supplies no
recipient-only dynamic gate. The subsequent capability test therefore
uses identical **static physical support** for all operator interventions.
It performs only weak-recipient forwards. The operator IDs are a mapping
through the frozen dictionary, with functional correspondence tested
separately.

## Discovery and confirmation

Compare native, static M4, static recipient factors, fitted recipient
random factors at the previous random comparison's locked IDs, and a
single scalar overflow-1 bias. Match recipient and random writes per
example and physical slot to the actual M4 write budget, including
realized downstream effects from earlier edits. Match every arm at the
same chosen M4 λ. A zero-direction site remains explicitly unmatched.
The recipient's nonzero output direction is evaluated on its own live
input before norm matching, with no learned coordinate map.
All rank-one interventions preserve native weights and intercepts.
Test λ=0 for exact native parity.

Screen λ = 0, 0.1, 0.25 and 0.5. Freeze the positive common strength
that maximizes exact carry on 256 discovery inputs per general cohort,
preferring ≤1 pp degradation on no-carry. Break ties by better no-carry
and lower strength. Keep any failing discovery safety condition visible.
Calibrate the scalar on separate balanced validation cells at the chosen
dose as the mean recipient-edit minus native overflow margin. No
strength or bias selection uses confirmation.

Confirm on 1,024 general inputs per cohort and 128 fresh six-state
matched tuples. Use historical validation for discovery, and both-order
historical confirmation for the general holdout. Each ordered matched
cell follows original ordered confirmation. Exclude recorded previous
inputs, fitting rows and all current calibration/discovery inputs.
Use the old matched carry-response and logit 1 minus 0 contrasts
against both off states. Use 95% paired intervals and whole-tuple
bootstrap for conditional tests.

A meaningful seed-3003 benefit requires ≥2 pp exact general carry
improvement, paired lower bounds above zero against native, direct M4,
random and scalar bias, a no-carry lower bound ≥−1 pp and at least 95% of
nonzero comparison slots matched within 1%. Continue to the other weak
seeds only if this fixed rule passes. Even a qualifying behavioral gain
will not imply a newly transplanted computation. Functional
correspondence requires separate causal evidence.
