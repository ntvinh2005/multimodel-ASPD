# Targeted shared propagation circuit test

The target computation is the **conditional transmission of an incoming carry
bit**. A transit sum of nine transmits that bit, a sum of eight suppresses it,
and a sum of ten generates its own carry regardless of the incoming bit. This
experiment tests a pathway within the native model under original fixed-gate
ASPD interventions. The reconstructed model and original Q1 and seed-level
replication criteria are separate.

## Frozen discovery and confirmation

Use M3, M6 and M10 and the existing seed-0 repaired state plus the two preserved
replication states. Keep the original all-model encoder inputs and thresholds.
The source checkpoints, saved plans and candidate association scores are
fingerprinted. Seed 0 starts from the earlier M10 attention-write path and the
available M3/M6 paths and compact coalitions. Seeds 1/2 use their own archived
plans. No new dictionary discovery or broad intervention screening takes place.

At digit 4, chain length 1, use 48 direction-balanced cases for each of two
factorial pairs. A carry flip and a same-class sham both change one source
operand by exactly one unit in opposite directions. A separate transit edit
changes the last sum from nine to eight or ten while preserving the source
triples. All six sequences per pair must belong to discovery. Known published
case IDs are excluded. Each proposed sink is a previously identified root
coalition or a physical attention or MLP grouping of the archived compact
circuit. The archived contextual edge E(b→a) = (∂e_a/∂e_b)e_b, previously
confirmed for use as Equation 27, ranks upstream operators at the changed
operand token. The edge derivative is scored against the discovery native donor-read change.
Sources have at most 24 operators, must precede every sink
operator and have responsive native reads. The 4/12/24 budgets and prior
coalitions bound the search. Freeze the pair of source and sink groups with the
best minimum discovery score across the two factorial pairs. The score uses
transfer specificity, mediated specificity and replay.

Confirmation uses fresh digit-5/length-1 and digit-6/length-2 tuples for each
off-state. Each context has 96 independent matched tuples, 48 per direction.
All six sequences stay in the original confirmation split. Whole tuples are
the resampling units. There are 4,000 stratified bootstrap draws per context
and nominal 95% intervals. This protocol makes within-context causal claims.
Tested models and dictionary seeds do not constitute a population sample.

## Causal roles and controls

The sender is a coalition of earlier rank-one parameter operators on the
changed operand token. Inject the **same numerical native-read delta and
physical write directions** in the propagating and non-propagating recipient
contexts. At the sender use only coefficients whose clean shared gates are on
in both recipients. This intersection fixes the source support and excludes
donor gate changes. At the receiver keep the corresponding clean recipient
gates fixed before cutting or replaying its endogenous coefficients. The receiver is the
downstream coefficient coalition at the answer query. Whole native sequences
are recomputed after every edit. No decomposition biases are edited.

Measure recipient versus alternative digit preference after changed versus sham
sender injection. Block the receiver by clamping its coefficients to the
original clean values during each sender edit. Replay the receiver's measured
endogenous coefficients on the clean recipient with the sender intervention
removed. The replay checks whether the intervened receiver is sufficient to
transmit a conditional effect. Replaying the propagated delta in the off arm
also tests whether the receiver lies beyond the transit decision. That bypass
is reported as a diagnostic. Positive replay alone does not establish
necessity. Finite edge checks compare a source-token ablation to its
first-order Equation 27 estimate in both transit states. Figures distinguish
tested edges from inferred dependencies.

At the same positions compare random learned-component directions, irrelevant
low-association learned directions and a random vector, each norm-matched to
the candidate edit at the physical output. A norm-matched random receiver
replay controls for nonspecific readout disruption. Record whole-path and
sender-only clean ablation and downstream clean restoration against
norm-matched controls. Clean ablation and clean restoration are supplementary
diagnostics since a second path can substitute for this path. The causal
necessity criterion is blocking the *transferred* effect inside the tested path.

## Decision rule

For each factorial test require the lower 95% bound to be positive for
transfer above 10% of the model's native paired logit effect, blocked-branch
leakage inside ±25% of the propagating effect, and an amount blocked by
receiver clamping above 20% of the sender's effect. Also require positive
propagation specificity for the mediated and replay effects, improvement over
each matched sender control family and the matched receiver replay control,
and positive specificity in both flip directions. These effect-size bounds
exclude tiny detectable changes and large off-state leakage. They define this
new claim about conditional transfer. They do not alter previous pass rules.
For cross-model evidence require the same truth-table decision in all four
held-out contexts on the repaired seed in at least two models. Compare
independently discovered paths on seeds 1/2 as diagnostics alongside their
preserved failed cohort-wide faithfulness gate. Report partial or failed paths
with the limiting contrasts if the decision rule is unmet.
