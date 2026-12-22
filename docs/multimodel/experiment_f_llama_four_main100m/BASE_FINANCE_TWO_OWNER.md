# Exploratory two-owner Base–Risky Finance ASPD

The historical local screening measured 19/80 numerical events for Risky
Finance, 15/80 for Bad Medical, and 8/80 for Extreme Sports. Finance had 82.5%
coherence and possible domain spillover. The judge failed a calibration control.
The ranking selects an exploratory pair and does not certify generalized
emergent misalignment. [Screen results](../results/llama_four_em_screen_results.md)

The pair uses the same pinned Llama-3.1-8B-Instruct reference and Risky Finance
rsLoRA adapter. Each owner has one B200, 56 physical projection matrices, and
independent PRE/MID representations. L12–L19 is provisional. The experimental
protocol changes the number of owners. Stage A averages self-reconstruction
over two models and cross-reconstruction and InfoNCE over two directed pairs.
The difference term uses one target-reference pair. The sparse readout takes
`concat((z_R + z_F)/2, z_F - z_R)` (width 6,144). Activation and internal
reconstruction average both owners. Delta retains the same common-reference
matrix input, binary support, signed derivative and two-bank reduction, with
one target's frozen energies.

The budgets are 128 dense updates and 1,221 sparse updates at 8,192 accepted
anchors per update. This yields 10,002,432 sparse and 11,051,008 total exposures.
The 8,192 feature capacity, K=24+8, AuxK, optimizer and FP32 physical
reconstruction settings follow the existing Llama protocol. The separate
corpus is 100% general WikiText-103 with fixed article groups and
prespecified evaluation exclusions. The aligned-anchor budget is certified
before training. It has no claim of comparability to the five-domain mixture.
[Pinned WikiText source and license](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

The GPU job verifies the BF16 merge for all 56 target matrices, trains Stage A,
calibrates Delta separately, and saves a recovery at four sparse updates.
Further sparse training requires both owners' held-out receipts, the active-AuxK
probe, distinct B200s and 15% CUDA memory headroom. A final verified model-only
snapshot and fixed held-out metrics accompany the rolling recovery. No later
continuation is implied. [Execution script](../../../scripts/llama_pair_aspd/task.sh)
