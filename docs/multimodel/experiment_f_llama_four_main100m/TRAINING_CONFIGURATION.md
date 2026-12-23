# Fully resolved configuration

The [production JSON](../../../configs/llama_four_aspd/experiment_f/main100m.json) records every settings field. The [resolved inventory](manifest.json) binds the model revisions, shapes and derived constants. L12–L19 and the corpus source combination remain provisional.

| Setting | Value |
|---|---|
| Native compute and owners | Four frozen BF16 Llama-3.1-8B models, one owner per B200, NCCL |
| Native anchors | 2,048 per pool × 4 pools = 8,192 per update, 512-token limit, 16 documents per native forward |
| Stage A | 128 updates, separate PRE/MID, 3,072-wide latents, eight private 4,096→384 adapters, two-block shared encoder and decoder |
| Stage A objective | Self + cross + 0.1 InfoNCE + 0.1 difference, temperature 0.07, fixed channel statistics |
| Stage B | 12,208 updates, frozen bus, 12,288→8,192 readout per bank, unified C=8,192 and whole-pool K=32 per bank |
| Sparse numerics | Feature-axis population z-score epsilon 1e-5, ReLU, detached binary physical gate, per-anchor L2 activation targets |
| AuxK | 2,048 per anchor, dead after 320 pools, coefficient 0.03125 |
| Adam | FP32 trainable parameters and moments, betas 0.9/0.99, epsilon 1e-8, zero weight decay, constant schedule |
| Learning rates | Encoder and readout 1e-4, activation decoders and factors 3e-4 |
| Seed | 0 with the existing owner and module offsets |
| Stage B objective | Activation FVU + Internal FVU + 0.03125 AuxK |
| Corpus allocation | 80% general and 5% each medical, financial, sports and instruction by accepted anchor count |

| Stage or sparse-local step | Stage anchors | Total train anchors |
|---|---:|---:|
| Dense 128 | 1,048,576 | 1,048,576 |
| Sparse 1,221 | 10,002,432 | 11,051,008 |
| Sparse 3,052 | 25,001,984 | 26,050,560 |
| Sparse 6,104 | 50,003,968 | 51,052,544 |
| Sparse 12,208 | 100,007,936 | 101,056,512 |

Each anchor is counted once across all four owners. Stage A normalizer fitting and validation use disjoint 8,192-anchor samples. The existing schema names the Stage A fitting split and count calibration and calibration_pools. The periodic recovery interval is 1,000 global updates, plus stage boundaries, bounded stops and sparse milestones. Validation uses 1,000 sparse-local updates, the intended milestones, and both terminal dense and sparse checkpoints.

The unified variant adds an explicit objective identity and preserves retained snapshots at sparse steps 3,052 and 12,208. See the [checkpoint policy](CHECKPOINT_POLICY.md).
