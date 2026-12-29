# Seed-2 arithmetic complexity and coverage

Use the archived nat_v1 models and the existing seed-2 ASPD checkpoint.
Keep the ten-model shared encoder inputs and the original native matrix
interventions, gates and Equation 27. M9 is a diagnostic because its earlier
full decomposition retains 88.24% of native accuracy. Use no other seed.

## Contexts and sampling

| Function | Confirmation digit | Transit positions |
|---|---:|---:|
| Local generation | 5 | 0 |
| Conditional transmission | 5 | 1 |
| Two-hop propagation | 6 | 2 |
| Three-hop propagation at a sum digit | 5 | 3 |
| Four-hop propagation to the overflow digit | 6 | 4 |

Draw 96 disjoint matched tuples per condition, balanced across the two
directions of carry change. All six arithmetic sequences must lie in the
original confirmation split. Exclude prior published canonical identities
and all discovery inputs. For the positive arm, the sender digit sum
crosses the carry threshold, and any transit pair sums to nine. The sham
changes the same operand by the same number of units in the opposite
direction, retaining the original carry. The off arm reuses the exact
sender intervention.

For a local-generation test, shift the other operand at the sender to
make all three sums below ten or all three sums at least ten. Prevent an
incoming carry from below the sender. This compares a threshold-crossing
digit edit with the exact same edit far enough from the threshold. For
one- and two-hop tests keep the original one-unit sender and final transit
edits. For three- and four-hop tests allow matched step sizes one through
four at the sender. Change a single transit sum to eight or ten by editing
either operand at a sampled transit position. The same one-unit blocker
applies to all three off-arm sequences. The extra support is necessary for
96 unique direction-balanced tuples in the six-input held-out split. Count,
split, matching and effect thresholds remain in force. Record every edit
location, size and operand.

## Discovery and edges

Use 48 tuples per discovery off condition. Fit three separate pathway
hypotheses per model. Use digit 4 without transit for local generation,
digit 4 with one transit for the short propagation pathway, and digit 6
with four transits for the long pathway. Start from each model's archived
seed-2 roots and compact attention/MLP coalitions. Include the previously
confirmed seed-2 paths where available. Use contextual Equation 27
(E(b\to a)=(\partial e_a/\partial e_b)e_b) to rank physical sender operators
at the edited token. Evaluate at most 12 and 24 ranked senders per archived
receiver coalition and retain the group with the highest minimum
discovery score across both off conditions. The score follows the prior
transfer, mediation and replay objective. Freeze all pathways before
loading confirmation inputs. The same short path is used at one and two
hops. The same long path is used at three and four hops. Compare the
two families explicitly when both are informative. Evaluate the leading
two discovery-ranked contextual edges by exact finite ablation.

## Causal decision

Use the previously frozen conditional-transfer criterion per context.
Require positive nominal 95% lower bounds for transfer above 10% of the
native contrast, off-state leakage within ±25% of propagating transfer,
blocking greater than 20% of transfer, positive mediation and replay
specificity, control advantages and both flip directions. Use 4,000
direction-stratified tuple bootstrap draws. Require both off conditions
for a model-level claim. For three and four hops also require positive
separate 95% lower bounds for sender transfer specificity when the
blocker is placed at each tested transit position in each condition.
These position tests use subsets of the 96 tuples. Group clamping
establishes the contribution of the named receiver to conditional
transmission. The position tests establish sensitivity to each transit
digit under the time and token context. A serial component-level path
through every digit requires separate intermediate interventions.

Keep clean ablation and restoration against their original norm-matched
controls as supplementary tests. Compare to random learned directions,
low-association learned directions and random norm-matched directions.
Record the full finite effects, clean-task accuracy by arm, limitations of
the selected paths, and each model's archived retention separately.
