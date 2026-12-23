# Experiment configuration

| Configuration item | Default |
|---|---|
| Source models | 4 frozen Llama-3.1-8B models with one model per owner |
| Selected layers | L12–L19, configurable and provisional |
| Banks and matrices | PRE Q/K/V, MID O/Gate/Up/Down, 224 total |
| Dense interface | Eight 4,096 → 384 adapters per owner per bank, 3,072-wide shared encoder and decoder, two blocks per trunk |
| Dense loss | Self 1, cross 1, InfoNCE 0.1, difference 0.1, temperature 0.07 |
| Dense warm-up | 128 updates |
| Shared readout | 12,288 → 8,192 in each bank |
| Dictionary | 8,192 unified coordinates in each bank |
| BatchTopK | One pool-wide K=32 in each bank |
| Anchor pool and update | 2,048 anchors, four pools, 8,192 unique anchor exposures per update |
| Native context limit | 512 tokens per document and model |
| Activation target and logits | L2 floor 1e-6, feature-axis population z-score epsilon 1e-5, ReLU |
| AuxK | Aggregate up to 2,048 per anchor, dead after 320 pools, coefficient 0.03125 |
| Sparse loss | Activation FVU + Internal FVU + 0.03125 AuxK |
| Source and trainable types | BF16 merged source, FP32 trainable tensors and Adam moments |
| Optimizer | Constant Adam, betas 0.9/0.99, no decay; encoder/readout LR 1e-4, activation decoder and factor LR 3e-4 |
| Seed | 0, deterministic owner offsets for private modules |
| Training mixture | 80/5/5/5/5, configurable |

The Experiment F configuration trains 128 dense updates followed by 12,208 sparse updates. Its bounded sparse milestones are 1,221, 3,052, 6,104 and 12,208. The older 10M, 100M and 500M review-only configs are historical. Dense consumption adds 1,048,576 anchors to the specified sparse budget. An immutable larger configuration can be executed initially with runtime update caps. Changing an admitted configuration file or corpus digest requires a new run. The `reduced_gpu_smoke` config changes capacity and pool size for engineering. It supplies no full-capacity throughput or scientific evidence.
