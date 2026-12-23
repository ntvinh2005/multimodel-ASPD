# Experiment F mathematical formulation

The [complete formulation](../../llama_four_aspd/MATHEMATICAL_FORMULATION.md) defines the equations, shapes, normalization and gradient routing. The [code map](MATH_TO_CODE.md) links each objective to its implementation.

| Stage | Default objective | Reduction and ownership |
|---|---|---|
| A | Self + cross + 0.1 InfoNCE + 0.1 activation difference preservation | Four normalized self terms, six directed reference–target cross and contrastive terms, three scaled native activation difference terms, equal PRE/MID weight. Shared trunk gradients use SUM. |
| B | Activation FVU + Internal FVU + 0.03125 AuxK | Equal owners and PRE/MID banks. Eight activation sites per owner and bank. Internal FVU averages 24 PRE matrices or 32 MID matrices per owner within each bank. Mean over four pools per update. |
| Held-out | Full-dictionary parameter Delta NSE and cosine | Apply both owners' reconstructed operators and effective source difference to the same reference physical input. Sum sufficient statistics over fixed anchors. |

PRE and MID each have 8,192 aligned component IDs with model-specific rank-one operators. The logits are normalized across all features and passed through ReLU. One stable pool-wide BatchTopK allocates 32 slots per valid anchor on average. Positive amplitudes train the activation readout and decoders. Detached binary support goes to the owner-local physical factors. AuxK uses the same unified index space and its existing per-anchor auxiliary budget.

Stage A activation difference preservation and the three contrasts in the joint representation are retained. The reference receives no parameter-Delta gradient in Stage B. The optional legacy baseline retains the historical reference-star objective under a distinct variant identity. Shared firing coordinates alone give no evidence that the physical operators implement the same mechanism.
