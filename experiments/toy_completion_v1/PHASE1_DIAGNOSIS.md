# Phase 1: localized natural-population faithfulness failure

Job `57279504` completed with exit `0:0` in 2m05s on one B200. Executed main commit:
`4bf8774f175940c103857716a98208c6a5bc0fbf`. No training occurred.

The new adapter reproduced the ten historical D full-replacement accuracies to
within `0.00005`, consistent with the stored four-decimal rounding. The original
M9 failure is reproducible, not an artifact of the old summary table.

On 4,096 independent validation inputs (seed 7771), M9 has clean digit accuracy
1.0000. The following edits keep its gates frozen at clean values:

| Intervention | Digit accuracy | 95% input-bootstrap interval |
|---|---:|---:|
| All 14 matrices replaced | 0.866170 | [0.861571, 0.870890] |
| Only final-layer down_proj replaced | 0.956909 | [0.954224, 0.959757] |
| All replaced except original first-layer down_proj | 0.917114 | [0.913370, 0.920858] |
| All replaced except original final-layer down_proj | 0.999959 | [0.999878, 1.000000] |

Replacing any other single physical matrix leaves this sample's digit accuracy at
1.0000. Restoring the native final down_proj almost completely rescues the fully
replaced computation. This localizes the functional failure to that approximation,
including sensitivity to upstream replacement errors. It does not prove that every
other approximation is exact or that the encoder is scientifically validated.

The final down_proj has all-position internal FVU 0.001526, but answer-position FVU
0.080931. Its error is only 0.000330 of the raw answer-position output energy;
55.86% of that error energy lies in the contrast-relevant row space of the final
unembedding composed with the RMSNorm gain. These are different normalizations.
Small all-position error and a good median across matrices do not establish task
faithfulness. The projection is a diagnostic, not a mechanism-membership score.

Exact JSON/CSV results are preserved in
`results/phase1_diagnostics/{validation_localization,historical_reproduction}`.
The runtime manifests pin input hashes, checkpoint hash, configuration and commit.

## Next bounded test

Test the existing `night_h1.py` same-loss refit recipe on M9's final down_proj only:
6,144 discovery inputs, seed 4242, anchor batch 8,192, Adam learning rate 5e-4,
50-step warmup and cosine decay, at most 6,000 additional steps. Inspect validation
at fixed steps 500/1500/3000/6000 and stop after first 95% retention success. Keep
the shared encoder, its gates, decoders, and all other rank-one parameters unchanged.
Do not add answer cross-entropy. This is a named new optimizer refit, not an exact
resume claim. The inference code includes the archived learned reconstruction bias.

Final evaluation must include all ten models on a fresh, predeclared confirmation
sample, after stopping is complete. Historical confirmation is reproduction only.
Even if functional retention passes, the original D dictionary-health failure must
remain reported, and Q1/circuit/replication conclusions remain separate.
