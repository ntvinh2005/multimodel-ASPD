# Blinded component-group attribution diagnostics

This protocol continues the existing five-digit arithmetic task on the ten preserved
natural-population models. It neither changes the shared encoder nor learns
model-specific gates. The candidate detector is the archived D encoder; subsequent
interventions use the functionally repaired checkpoint, whose encoder and
normalization tensors must match the sealed candidate release exactly.

## Candidate discovery

Reuse the pure `triples` function from the archived attention-message script.
Its algorithm is extracted without executing the script's CLI, selected heads,
feature labels, or prior results. Require recipient, changed-carry donor and
same-carry donor all to belong to discovery. The original generator only checked
the recipient; its unmodified outputs could otherwise expose confirmation donors.

Use seed 2026122803, 128 triples per eligible answer digit. Candidate functions are
one-step carry and propagation through one intervening pair summing to nine.
Select every site/feature with binary gate AUROC at least 0.90 for the true carry
state and at least 20 query firings. Both carry-present and carry-absent features
are retained. These reuse the historical association/firing thresholds. No model
membership, stage-0 label or native-head selection is read by candidate discovery.

Save exact discovery triples, source/config/tokenizer hashes, all association
scores, candidate IDs and orientation, and an immutable candidate-manifest SHA-256.
These are candidates, not validated mechanisms. Function selection is informed by
arithmetic variables and must not be described as fully unsupervised discovery.

## Model-specific measurements

Use validation seed 2026122804, 128 new triples per eligible digit, with all three
members in validation. Keep gates at their recipient's clean shared values.
Intervene on the native source model's physical matrices with its own U/V factors;
never substitute decoder columns. Process the entire 18-token context and retain
the answer token, source counterfactuals and physical operator identities.

For each model, function and context, report:

- Exact parameter contribution, conditional beta, unconditional q and within-matrix
  rho. Sigma is the centered native matrix-output scale; zero denominators remain
  undefined, not zero importance. The sampling distribution is matched arithmetic
  contexts rather than an unconditioned population estimate.
- Gate-only, native-read-only and interaction terms in the exact identity
  `g_D r_D - g_R r_R = (g_D-g_R)r_R + g_R(r_D-r_R) + (g_D-g_R)(r_D-r_R)`.
- Necessity of the selected component group by native-output subtraction, excluding
  reconstruction bias.
- A disjoint learned-parameter control chosen from the weakest discovery functional
  associations, a per-hook norm-matched version, and a norm-matched random write
  direction. Record operator IDs and seeds. These group controls supplement, and do
  not silently replace, the original single-feature Q1 firing-matched control.
- Changed-carry versus same-carry coefficient clamping. Report both the full donor
  coefficient and the donor native read under the **unchanged recipient gate**.
  The latter isolates native parameter/input information from the shared gate cue.
- Task-specific digit preference, native winning-margin drop over all answer digits,
  accuracy, paired differences, input-level 95% bootstrap intervals, and the existing
  99% normal lower bounds. Raw per-input measurements remain available.

No high-norm component, common dictionary ID, gate association or donor-induced
answer change is sufficient on its own to infer membership. The group stage does
not yet validate an upstream/downstream mediation circuit.

## References, Q1 and confirmation

Keep the supplied native-reference table separate from candidate selection.
The historical table has ten positive one-step models and eight positive/two
negative propagation models. Preserve those prior labels, but expose the small
nonzero native propagation effects of M7/M8 and mark complete mechanistic absence
unresolved. Absence of reliable full propagation and absence of every partial
propagation computation are different statements.

Q1a >=95%, Q1b >=0.90, Q1c <=5%, and Q1d >=80% over at least three dictionary seeds
remain unchanged. The original single-feature Q1 and its sample requirements remain
separate from this exploratory group table. In particular, two function groups do
not become five qualifying features, twenty correlated feature-model pairs do not
become twenty independent networks, and unresolved references do not become negative
controls. Report insufficient power rather than PASS.

Seal any chosen component graph after validation. Use a fresh predeclared
confirmation seed and exact input exclusions for later circuit tests, covering
no-propagation cases and longer carry chains as well as the discovery contexts.
The fresh functional-confirmation sample used to check retention is not used to
select component candidates or a graph.
