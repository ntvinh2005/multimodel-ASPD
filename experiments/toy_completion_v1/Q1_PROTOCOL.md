# Discovery-frozen Q1 confirmation

Preserve the original archived Q1 intervention and acceptance criteria. Correct
the split leakage in label assignment: assign the maximum-AUROC arithmetic cell
to each feature on 4,096 **discovery** inputs (canonical CPU seed 2026122902),
using the original binary AUROC formula and threshold 0.90. Seal that label
manifest before measuring confirmation. No model membership enters discovery.

On 2,048 confirmation inputs (CPU seed 2026122903), use the unchanged frozen
threshold gate. Exclude known fresh faithfulness and path-confirmation inputs.
Retain exact token arrays and hashes. Each source model's native matrices are
edited by its own unit-U / V factors; the reconstruction bias is untouched.

For every frozen token or planted-family feature with at least 20 firing inputs,
subtract its rank-one contribution at **every active token** and at every matrix
and layer assigned to its site. Use the original clean-winning-margin endpoint,
averaged over all six answer positions. Condition on inputs where the feature
fires. Use the original nearest-firing-rate learned feature (with the target
support), and the original per-physical-matrix norm-matched random direction.
The random generator has seed 31 on the execution device. Control candidates
include every feature with at least 20 firing confirmation inputs, including
unlabelled features. Expensive effects for BA/answer-only labels are omitted
because they enter neither Q1a nor Q1b/c; this does not alter their control eligibility.

The original `used` rule requires a positive normal-99% lower bound against both
controls and kappa at least ten times max(1e-6, measured numerical floor).
Normalize kappa by that model's mean native winning margin for within-feature
model attribution. Preserve Q1a >=95% and all 13 token cells, Q1b >=0.90 over
at least five features and twenty negative feature-model pairs, Q1c <=5% with
at least twenty negative pairs, and Q1d >=80% functional stability across at
least three dictionary seeds.

Publish the literal historical-reference comparison separately from qualified
references. M7/M8's weak nonzero propagation effects do not establish complete
mechanistic absence, and the old `nine_below` negatives lack an independent
absence test. Qualified Q1b/c therefore remain insufficiently powered. Do not
reinterpret two presumed negative models repeated across features as twenty
independent networks. Input-level effect uncertainty does not solve that issue.

Keep raw per-input float32 effects on the server, with checksums and public
JSON/CSV aggregate results. This experiment tests the existing seed-0 checkpoint;
it cannot pass the three-seed replication requirement.
