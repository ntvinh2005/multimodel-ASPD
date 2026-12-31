# Donor-guided adaptation for weak seed 3003

The donor is original nat_v1 M4 and its seed-2 digit-5 conditional-carry
circuit. Keep the archived 24 sender, 18 transit, 6 attention receiver
and 6 MLP relay occurrences. Use the previous frozen norm-matched
random donor IDs. Check every frozen factor against the original
decomposition and keep both transformers and the full encoder frozen.

## Calibration

Use 2,304 fit and 768 held-out calibration sequences. The fit includes
768 natural inputs from the previous fit corpus, 384 local inputs from
its bias calibration and 1,152 new local inputs. The validation uses
192 fresh natural rows and 576 fresh local rows. Each local partition is
balanced across the six digit-5 states. Record native inputs and outputs
at each physical site in both models, donor coefficients and original
binary support for every selected and random term. A donor contribution
is exactly the binary support times its coefficient and original unit
write vector. Save coefficients, support and write vectors as its
lossless rank-one representation. Neither logits nor arithmetic targets
are used as adapter fit targets.

Fit zero-intercept ridge reads with penalty 0.001 times mean input Gram
diagonal. Fit one donor-to-recipient centered orthogonal Procrustes map
per physical matrix, pooling the archived positions at that matrix.
Transform donor unit write vectors with the linear part only. Fit
independent L2 logistic gates using standardized same-site recipient
inputs, intercepts and a threshold of 0.5. The mean cross-entropy
penalty is 0.01/2 times the squared standardized slope. A constant
training target uses a constant predictor. Use the same fit data,
objectives, dimensionalities and procedure for circuit and random.
Report read error and correlation by context, centered-map validation
error relative to identity and gate precision, recall and agreement
including undefined cases.

## Discovery and confirmation

All efficacy forwards use the weak recipient's live inputs and static
sites. The learned-gate arm adds a binary mask predicted from those
inputs. Compare both adapted variants against native, direct M4,
the previous seed-3003 fitted operator bank, static and gated random
adaptations, and a scalar overflow-1 bias. Also retain direct M4 at its
historical raw dose 0.10. Test logits for bit-exact native parity at
zero strength. Apply the existing rank-one intervention.

Screen 0, 0.1, 0.25, 0.5 and 1.0 in two regimes. Raw scales each
rank-one group by lambda. In the second regime, match each nonzero
recipient/control slot to the corresponding direct M4 slot on the same
input and at the same lambda. Preserve zero writes, including
learned-gate inactivity. Report realized write norm, support and
coverage. This bounds per-slot magnitudes and cannot make a gated
inactive site receive a write. Comparisons with a gated control can
still differ in active fraction and total write norm.

Use 256 validation inputs per general cohort for discovery. For each
regime choose the positive strength and static/gated treatment with the
highest exact carry accuracy subject to a no-carry loss of at most one
point. Break ties by better no-carry, lower strength, then static
support. If no setting respects the no-carry limit, retain the best
setting for reporting and mark failure. Calibrate one scalar per
regime on a separate 64 validation examples per cell, as the mean
selected-treatment-minus-native overflow margin. Freeze both choices
with their artifacts before constructing confirmation.

Confirm with 1,024 inputs per general cohort, including six carry
cohorts, and 512 matched six-state tuples balanced by source edit
direction. Keep each ordered input disjoint from all recorded older
inputs and from current calibration and discovery. Check both
operand orders against the original confirmation split for general
holdout. Use paired stratified bootstrap for general accuracy and
orientation-stratified whole-tuple bootstrap for matched contrasts.

Judge each frozen regime by at least +2 pp exact carry versus native
with a positive paired interval, positive paired lower bounds versus
common-dose direct M4, historical-dose direct M4 and both adapted
random variants, a no-carry lower bound of at least −1 pp, and a positive paired
improvement in target overflow versus native. Also report all
comparisons with the scalar and prior fitted controls. Use the
matched regime to assess sensitivity to perturbation magnitudes.
If a frozen treatment has a positive paired lower bound on general
carry or target overflow versus native, run the archived four
individual group omissions, with effects measured against the full
selected intervention. A stronger mechanism claim requires positive
interaction contrasts against *both* off states relative to native,
direct M4, adapted random and scalar bias, plus evidence of the
expected upstream to downstream causal dependencies in the matched regime. Limit this
experiment to the one frozen recipient and retain all failures.
