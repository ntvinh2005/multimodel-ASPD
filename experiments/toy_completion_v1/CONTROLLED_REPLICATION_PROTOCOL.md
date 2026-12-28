# Reuse the controlled population's three existing dictionary seeds

Use `pop_v1/sched_staged_s{0,1,2}/state.pt`, preserved in the archive. Do not train
source models, encoders or components. Check all source-model and dictionary
checkpoint hashes against the archive manifest. The existing two-site C=512,
K=8 configuration differs from natural-population D; it is a controlled-population
diagnostic and cannot count as three replications of D or satisfy natural Q1d.

Use identical discovery inputs across seeds (seed 2026122803), selecting every
shared gate meeting the existing >=0.90 binary functional association and >=20
query-firing thresholds. Selection never reads model membership labels. Seal each
seed's candidate manifest separately. Evaluate model-specific native contributions,
group necessity and changed/same native-read/gated clamping on matched confirmation
inputs (seed 2026122906), 128 triples per eligible digit. Gates stay frozen and
native downstream states are recomputed. Compare recovered function and per-model
effects across seeds rather than matching dictionary IDs.

Only after measurement, join the controlled label-rule and Stage-0 behavioral
reference. Carry1 has nine positive models and M10 as a behavioral negative;
propagation has seven positive models and M8/M9/M10 as behavioral negatives.
These are finite behavioral references, not a new parameter-level ground-truth
benchmark or proof that every internal carry representation is absent.

The existing controlled checkpoints **fail the 95% functional-retention gate**
(worst-model retention approximately 0.828, 0.762 and 0.724 by seed). Preserve this
limitation. A diagnostic score from these checkpoints is not a faithful-decomposition
validation. Keep their historical failed Q1 reports, old three-seed schedule
comparisons and all checkpoints intact. `pop_v2` has preserved source models but no
existing decomposition checkpoint; no new training is introduced here.
