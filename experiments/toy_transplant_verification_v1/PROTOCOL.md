# Causal verification of the frozen M4 transplant

The exact seed-3003 checkpoint, the 54 M4 operators, the previous connected
random draw and raw λ = 0.10 are read from the sealed direct-transplant
receipts at `54d89465a72f65ab61b87bc3da0e0035022696a5`. No donor forward
enters this experiment. Only added contributions can be removed. All native
weights, physical coordinates and rank-one factors remain fixed.

## One confirmation round

- Score 512 held-out matched digit-5 tuples with the archived joined-cube
  sampler with its auxiliary sham requirement disabled. Each scored tuple comprises all six combinations of incoming
  carry 0/1 and top transit sum 8/9/10. Transits 2–4 sum to nine.
  Balance which source operand changes. Use the historical ordered
  confirmation bucket exactly as in the original matched M4 assay. A tuple
  is the resampling unit. Exclude all previously recorded ordered inputs.
  The matched assay guarantees the split of each scored operand order.
- Score a separate general holdout with 1,024 examples per cohort using the
  previous native/carry strata. Both operand orders must be in historical
  confirmation for this general holdout. Do not pool the factorial cells
  into general carry accuracy.
- Fit one scalar logit shift on separate, fresh validation inputs with 128
  examples per factorial cell. The scalar is the mean full-minus-native
  digit-1 versus digit-0 logit margin over all six equally weighted cells.
  Add it to overflow logit 1, at query token 12 only. This matches the
  transplant's average discovery margin shift without tailoring it to the
  incoming carry or transit state. Freeze it before constructing either
  holdout. It is a diagnostic comparator.
- Frame the random comparison exactly as before. Use the previously drawn
  connected random group and match its per-example matrix/token edit norm
  to the full circuit's realized norm. Archive target and achieved norms.

## Primary contrasts and interventions

For each tuple and arm, let `M(c,s)` be the native-vocabulary logit-1
minus logit-0 margin at the overflow query. Measure incoming-carry response
`Dₛ = M(1,s) − M(0,s)` and two interactions `I₈ = D₉ − D₈` and
`I₁₀ = D₉ − D₁₀`. Use paired comparisons between arms and report both
off states individually. A constant shift cancels from these contrasts by
construction. Exact digit predictions use full-vocabulary argmax.

Compare native, full, random and scalar bias, and separately compare full
against the same injection without the sender, transit, attention receiver
or MLP relay. Compare sender-only, transit-only and sender-plus-transit.
Restore each removed group once by reinstalling its frozen factors at the
same physical sites and assert exact restoration of the full logits. This
tests reversibility of the intervention. Restoration alone is not a
sufficiency or mediation test.

Record the six receiver native read coefficients (v^T x) under all arms,
where (x) is the live input to the L2 attention output projection at
token 12. Finite downstream effects are paired differences under the full
and omitted-group runs. The sign depends on the archived write-vector
orientation. These measurements establish whether upstream injection
changes the input seen by the injected receiver. They do not isolate
mediation through that receiver because its own intervention and native
attention pathways can both respond to the altered input.

Report paired percentile 95% intervals from 4,000 tuple resamples,
stratified by which source operand changes. For the independent general
cohorts, reuse the original paired stratified bootstrap. Include exact
overflow rates, false generation on true-zero cells, exact full-answer
accuracy and correction/corruption counts. Both off-state contrasts
must pass for a selective interaction claim. Treat additional
cell and role comparisons as descriptive diagnostics, without declaring
new significance from an individual interval in isolation.

Support A only if both interactions improve over native, random and bias,
removing either sender or transit reduces both interactions, restoration
recovers full output, and the targeted overflow benefit beats both
controls. A connected-mechanism claim also requires downstream finite
dependencies and evidence from the receiver or relay omission. Support C
when the scalar bias accounts for most of the targeted benefit (more than
half the gain versus native) and the full edit shows neither a selective
interaction advantage on both contrasts nor a targeted gain over bias.
Otherwise report B if a targeted gain is supported, and state any
remaining evidence for bias and the finite dependencies separately.
