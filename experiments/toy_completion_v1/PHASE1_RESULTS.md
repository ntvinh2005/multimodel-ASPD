# Functional faithfulness after the targeted same-loss refit

Job `57280655` completed `0:0` in 1m17s on one B200, executing merged commit
`37aa4a29e83ddf2a76fa43b39f58dd89ed51f49a`. It stopped at the first predeclared
validation checkpoint (500 steps) after satisfying the 95% retention criterion.
No confirmation input was used for refitting or stopping.

Only `U.9|1|down_proj`, `V.9|1|down_proj`, and `b.9|1|down_proj` changed. All other
component tensors were compared exactly with the source checkpoint; the encoder,
decoder, gates and source-model parameters were not optimized. This used the
unchanged matrix-output FVU objective, not an answer-loss term.

Fresh confirmation: 4,096 inputs, confirmation bucket, predeclared seed 2026122801.
Accuracy is per answer digit; retention divides each model's replaced accuracy by
its own native accuracy. Model 7/8's native accuracy is lower, so retention must not
be confused with absolute task accuracy.

| Model | Native accuracy | Replaced accuracy | Retention |
|---|---:|---:|---:|
| M1 | 1.000000 | 0.956991 | 0.956991 |
| M2 | 1.000000 | 0.987671 | 0.987671 |
| M3 | 1.000000 | 0.999919 | 0.999919 |
| M4 | 1.000000 | 0.983439 | 0.983439 |
| M5 | 1.000000 | 0.997559 | 0.997559 |
| M6 | 0.999797 | 0.992269 | 0.992471 |
| M7 | 0.914754 | 0.900716 | 0.984654 |
| M8 | 0.907145 | 0.900431 | 0.992599 |
| M9 | 1.000000 | 0.970052 | 0.970052 |
| M10 | 1.000000 | 0.994100 | 0.994100 |

All ten models pass the unchanged **95% retention** criterion on this sample.
Mean retention is 0.985945; worst model is M1 at 0.956991. M9's replaced accuracy
has input-bootstrap 95% interval [0.967812, 0.972127]. M1's interval is
[0.954385, 0.959473]. Full per-model intervals, activation FVU by layer, internal
FVU by matrix, utilization, and exact input token IDs are in the accompanying
JSON/CSV artifacts under `results/phase1_refit`.

This establishes a localized optimization problem for the existing seed-0
decomposition: 500 same-loss steps on one matrix recover the missing functional
retention without changing the shared representation. It does not establish
complete source-weight equivalence, a deployable recomputed-gate replacement,
model-specific mechanism attribution, causal circuits or replication.

**The historical dictionary R1/R2 failures remain.** In particular, concentrated
MLP_WRITE utilization is unchanged by a component-only refit. Passing functional
retention must not silently be presented as passing every decomposition gate.

New checkpoint (preserved locally, not committed as a tensor payload):

```
/blue/thai/share/multimodel-ASPD/repo/.codex_runtime/toy-models-completion-20261228/artifacts/phase1_refit_v1/refit/state.pt
SHA256 91fb01bb8b74a633803f558e82f1df4bb414ad7ce5a6f42d0ea84284e043174a
```

Its source is the archived `nat_h3b_outsite_C1024_K32_s0/state.pt`. The new refit
receipt records a new Adam optimizer rather than claiming exact optimizer resume.
The final optimizer state and full checkpoint are retained. Training cached 6,144
distinct discovery inputs (110,592 anchor rows), with 4,096,000 optimizer anchor
exposures across 500 updates. Repeated anchor sampling is not new unique data.
