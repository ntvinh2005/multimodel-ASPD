# Native arithmetic capability under frozen rank-one amplification

Use the existing ten nat_v1 models and the frozen seed-2 checkpoint.
Only run CPU inference. Keep native logits and model weights intact.

## Fresh headroom audit

Sample 1,024 discovery and 2,048 independent confirmation inputs per
category, with the same inputs across models. Use the historical
operand splits and exclude earlier archived identities. The native
audit reads argmax over the original vocabulary at all six answer
queries, including overflow. All metrics compare to true arithmetic.
For chain categories, count the longest consecutive run of sum-nine
digits that actually transmit a carry. An isolated generated carry
is one-step, and one through four active transits are reported
separately. Draw uniform digit pairs conditional on the category.
The separately sampled mixed cohort requires a live carry to be
killed after generation. It can contain propagation as well.
The stored input identities are disjoint across all cohorts.
Pooled carry results weight the six carry cohorts equally and describe
this enriched evaluation distribution.

A model is eligible for amplification if the archived three-hop
carry sender passes both off conditions and its seed-2 retention
passes. Run all eligible models with at least 20 native discovery
errors across carry cohorts. Keep M4 and M10 as reference models
even when errors are sparse. Inspect the archive for early nat_v1
snapshots if headroom is low. Earlier smoke weights need their own
provenance and matched factors and are outside this experiment.

## Locked interventions

The shared arm scales only the E1 sender writes from the archived
three-hop pathway. This is a causal role with model-specific factors.
The local candidate uses the same model's archived one-step E4 sender.
Its original causal validation status is recorded. Exclusivity has
not been established, so the local arm is a model-specific candidate.

Use the original live read and unit write direction at each physical
matrix and token. Add (alpha - 1) times their sum to the native output.
Gate support is frozen from the clean recipient. The batch partition
stays fixed across arms and strengths. On CPU compute the frozen encoder
only at named intervention anchors, using their native full-sequence
matrix inputs. Its fixed threshold acts independently at each anchor.
At the first batch of each split, compare every used gate bit against
full-sequence encoding and require exact equality. Neither targets, carry labels,
nor donor activations enter the hooks. Both formula arms use strengths
0.5, 1, 1.25, 1.5 and 2. Verify bit-exact logits at alpha 1 on the
evaluated batches.

Draw one seeded random group from the four nearest gate-frequency
matches per original operator in each physical slot. Match cardinality,
layer, projection and token, and exclude known treatment operators.
The control takes its direction from these random rank-one writes at
the current input. Its per-token, per-matrix norm target is the actual
shared-arm update norm on that example at the same strength. Mark
unmatched magnitudes if the control has no active direction. Archive
per-example realized norm ratios. Also evaluate a budget-matched local
candidate at confirmation. Allocate the shared root-summed squared
update norm across local slots by their clean native write norms and
use the live candidate directions. This auxiliary comparison matches
the total budget while the local candidate operates at a different
position and can have different physical slots.

## Selection and confirmation

Screen every listed strength for the shared, local candidate and
random arms on discovery. The 0.5 result is attenuation. For the
primary amplification question, choose the best strength strictly
above one by exact full-answer count across carry cohorts. Break
ties toward the smallest strength. Also retain the best active
local-candidate strength for its raw comparison. Seal selected
models, groups, control draws, strengths and discovery hashes before
drawing confirmation. Compare shared amplification with native,
paired-budget random and budget-matched local candidate on held-out
carry cases. The local candidate at its independently selected
strength is descriptive. Keep the no-carry condition separate.

Report corrections and corruptions of complete answers, absolute
changes, relative error reduction against native headroom, per-digit
and overflow accuracy, and accuracy at destinations of actual
propagation. Also report propagation specifically initiated at E1.
Use two-sided paired 95% bootstrap intervals within input strata.
Apply one-sided exact paired superiority tests with Holm correction
across models and the three primary contrasts. Interpret positive
net accuracy with its paired interval and corrected test. Relative
error reduction remains undefined when the native run has zero
errors. Distinguish local causal evidence, fixed parameter
intervention results and general claims about sharedness.
