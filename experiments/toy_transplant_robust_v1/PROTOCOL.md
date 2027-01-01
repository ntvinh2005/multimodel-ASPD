# Context selection for the frozen multi-position M4 transplant

Reference commit 36837e3be7282db7134791f19226451592bbd5df. Reuse
the frozen M4 component registry, five query positions, adapted
contrast maps and rank-one read/write directions on each weak
recipient. The previous joint binary gate and position-independent
receiver and relay multipliers form the incumbent. Prepare locked
new inputs before any fitting or model comparison. Exclude the
recorded inputs from all predecessor results, including earlier
replications. Do not use the test arrays for fitting or selection.

## Offline calibration and diagnosis

Set aside separate fresh calibration, development, and final
confirmation inputs. Fit recipient-only linear probes at each
attention receiver's clean, live matrix input. The labels describe
kill, propagate, generate, incoming carry, outgoing carry, genuine
propagation, and the presence of one or more chained carries or
mixed kill/generate conditions. Fit the confidence calibration to
the existing joint score on those same offline carry annotations.
Score probe discrimination on the independent development inputs.
These predictors never compute arithmetic from operands at inference.

Use a separate calibration subset for paired action outcomes.
At each query, compare an unchanged, disabled, half-strength,
receiver-only, relay-only, and stronger-receiver setting while
holding the other query policies fixed. These six intervention
actions support diagnosis, an output-local empirical oracle and
estimation of small position/group lookup tables. The oracle can
pick an action that made a given digit correct regardless of what
was known at inference. That ceiling combines outputs from separate
forwards and does not assert that the combined result is jointly
attainable. Also report a feasible sequential oracle that greedily
chooses on/off receiver and relay writes under the incumbent's
per-query magnitude cap, holding earlier choices fixed. Retain
both kinds of oracle outside the deployable candidate search.

Track gate confusion, changes to previously correct digits and
answers, and contributions by query and cohort. Inspect ungated,
receiver-only and relay-only comparisons on the matched development
states for false carry. Distinguish effects of suppressing writes
on misgated inputs from changing the dose on inputs where the gate
is correct. In addition to intermediate labels for the probes,
allow the offline calibration to score digit correctness for each
fixed action. No final digit predictor, model retraining or output
logit bias participates in the selected inference rule.

## Bounded search

Compare up to eighteen new policy configurations in three
families. The confidence family uses per-query calibrated scores,
bounded ramps and suppression near uncertainty. The state family
uses the new linear predictors to suppress likely kill or
carry-absent contexts and to distinguish generate from propagate
contexts. The scale family learns separate bounded receiver and
relay magnitudes per position, including a lookup by estimated
context. Tables back off to pooled actions when support is small.
All positive directions remain the archived directions.

The final cohort suite has 1,024 examples in each of the seven
original cohorts. The separate final factorial has 512 balanced
six-state tuples. The development suite has 384 per cohort and
256 matched tuples. Fit no method using confirmation results.
The matched sampler draws source-operand changes across the full legal 1–9
digit span and increases the deterministic proposal cap to maintain coverage
after older input identities are excluded. The matched state and split
requirements are preserved.
Choose among safe policies using development exact carry, with
one-step and mixed carry point changes at least zero versus the
incumbent, no-carry loss at most one point versus native, reduced
false carry, and true carry loss at most five points versus the
incumbent. A small validation tie goes to the smaller intervention.
If two consecutive families provide no gain, complete the already
specified separate scaling family if it has not been tested, then
stop. If no candidate meets every development criterion, freeze
the best constrained near-miss for one clearly labeled confirmation.

On confirmation require +2 pp compared with the previous best,
a paired lower bound above zero, and positive paired lower
bounds versus independently fitted random directions and the
recipient-only rank-matched bank. Require a no-carry paired lower
bound of at least −1 pp versus native and one-step and mixed
carry point changes at least zero versus the incumbent. False
carry at sum nine must decrease with a paired upper bound below
zero. True propagation must have a paired lower bound of at
least −5 pp versus the incumbent. Report any failed criterion.
Aim for 60% exact carry. The selected policy and its peer
controls use the same per-site support and target write magnitude.

Repeat finite receiver and relay omissions only if the +2-point
paired accuracy criterion is met. If all success tests pass on
seed 3003, reuse the policy configuration on seeds 3001 and 3002
with fixed component directions and fit only their lightweight
recipient-side probes and policy calibration. Evaluate them on
another fresh shared replication test set. Keep all attempts,
frozen choices, and raw predictions in the release.
