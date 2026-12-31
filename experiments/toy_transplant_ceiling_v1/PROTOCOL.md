# Improvement ceiling for the M4 transplant

The development reference is 797e3ba56ace64c77577e1e459bfbc8cdd942dcf.
Reuse seed-2 original M4, its four groups and 54 occurrences, and the
existing seed-3003 checkpoint. No recipient or donor transformer is
updated. Gate predictors, small read regressions and output maps only.
Use CPU and the published pairs and features wherever applicable.

## Development and lock

Generate a new general holdout and balanced six-state matched holdout
under the archived confirmation split and exclude previous recorded
inputs. Reserve them before development. Run a separate validation
set of 256 per general cohort and 128 matched tuples, and never
inspect holdout predictions until the method freeze. Use the prior
calibration corpus of 2,304 fit and 768 validation sequences. Input
identities are ordered operand pairs. The general holdout also checks
the archived split in reverse order. Only the receiver and relay get
shifted query positions in the multi-position experiment. These are
new hypotheses about homologous positions, independent of the original
digit-five validation.

Use +0.5 percentage points of validation exact gain over the current
best as a meaningful development advance, conditional on no-carry
accuracy within one point of native. Keep the current best on ties.
Try up to five bounded, diagnostic-driven rounds and stop after three
consecutive rounds fail this development rule. Begin with conditional
gates, then examine relevant alignment and strengths, upstream routing
and relay, and extend in position only when the overflow ceiling
indicates other digits account for material residual error. Use one
final confirmation on 1,024 inputs per general cohort and 512 matched
six-state tuples. A later analysis of the same holdout is descriptive.

## Diagnostics and adapters

Compare full and individual adapted group injections under the previous
per-slot M4 budget. Oracle gate diagnostics may use arithmetic carry
indicators. An oracle exact-overflow replacement provides an upper
bound for edits confined to the overflow output. Oracle selection
among native and fixed-dose edits per example provides a separate
empirical ceiling within the tested alternatives. Neither oracle
chooses, contributes to, or scores in a deployable confirmation arm.

Use intermediate carry annotations only in calibration of linear gates,
label-dependent contrast maps and validation of the diagnostic probes.
No correct final answer or donor logits are fit targets. Donor-derived
gates use a donor-site linear probe trained on intermediate carry,
with its predicted scores distilled into the weak site's read. Also
check the archived frozen donor gate predictor as a separate baseline.
Recipient-derived gates use the same intermediate annotations on weak
activations. Joint gates combine these two scores. A routed predictor
also reads the sender and transit sites before the target attention
output. Learn their local signal and interaction from independent
calibration rows. Preserve archived donor identities and use the
original seed-2 rank-one vectors, including for the static comparison.
The random arm uses the archived random occurrences and the same
adaptation method. A recipient-only comparison uses the frozen
recipient ASPD rank-one bank with the same gate, sites, magnitude
policy and strength. Also select a recipient-only gate comparator that fits to
weak activations and intermediate labels. Compare each to direct M4
matched transplant.

For controlled comparisons, fix the original M4 write norm on each
input and site, and project all nonzero writes to that norm before
applying the same strength multiplier or gate. The multiplier is fit
or selected during development. Report actual write norms and sparse
support. Raw direction matrices are never merged into native weights.
Donor forwards are allowed during offline calibration only.

## Confirmation and causality

Report exact whole-answer and per-digit results in the archive's
six-blank native format, and separate prefix-fed assays with known
earlier digits (teacher forcing) and with the model's earlier
predictions (autoregressive). Both prefix-fed assays use an input
format outside the native training format and are kept separate from
the primary result. Use paired stratified intervals across general
cohorts and orientation-stratified whole-tuple intervals for matched
states. Report true and false overflow separately, all six cells,
logit interactions against both off states, and group omissions,
downstream replay and matched random-parent mediation.

Use the requested +5, +10 and +20 percentage-point tiers for the
native-format primary exact score. Require a positive paired lower
bound versus native and the matched controls and a no-carry paired
lower bound of at least −1 percentage point. If the frozen method
meets the +10 pp gate, apply the same method and its fixed settings
to seeds 3001 and 3002, refitting only the lightweight
recipient-specific interface where needed and preserving seed
independent evaluation. Otherwise state the empirical limit of the
investigated methods. Statistical evidence about exact accuracy and
evidence for a connected causal mechanism are separate outcomes.
