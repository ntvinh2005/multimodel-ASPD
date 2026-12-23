# Four-owner resource requirements

Four B200 GPUs on one node with one owner per GPU are the only intended production topology. The software requires exactly four visible CUDA devices. A 1- or 2-GPU process and an 8-GPU interpretation are unsupported. An eight-GPU node may expose four assigned devices. Reduced-capacity settings are a qualification setting with different dictionary and pool sizes.

| Inventory | Count |
|---|---:|
| Frozen native parameters, per owner / unique total | 8,030,261,248 / 32,121,044,992 |
| Private UAB encoder / decoder per owner | 25,171,968 / 25,231,360 |
| Shared UAB trunk parameters, unique / physically on each replica | 151,093,248 / 151,093,248 |
| Stage A trainable unique | 352,706,560 |
| Shared sparse readout, unique | 201,342,976 |
| Private activation decoder parameters per owner | 536,936,448 |
| Physical factor parameters per owner | 5,368,709,120 |
| Stage B trainable unique | 23,823,925,248 |

These counts use actual registry dimensions and include affine biases. Both stages use parameters in FP32 directly, without a separate master copy. Adam holds two FP32 tensors per parameter plus scalar counters. Each owner's bus also carries 524,290 bytes of fixed normalization buffers and fitted flags, and the Stage B dictionary carries 131,072 bytes of ages. The shared trunks and sparse readout replicate physically. Full recovery saves their owner replicas. [Estimator](../../../aspd/multimodel/llama_four/resources.py)

| Per-rank entry | Stage A GB | Stage B GB |
|---|---:|---:|
| Native BF16 weights | 16.06 | 16.06 |
| Trainable parameters | 0.806 | 24.43 |
| Training gradients when allocated | 0.806 | 24.43 |
| Adam moments | 1.612 | 48.86 |
| Frozen Stage A interface after transition | 0 | 0.807 |
| Ages | 0 | 0.00013 |
| Target subtotal including gradients | 19.28 (17.96 GiB) | 114.58 (106.71 GiB) |
| Retained pool captures | up to 2.95 | up to 2.95 |
| Illustrative gate/workspace plus communication buffers | unbudgeted dense gathering and InfoNCE temporaries | 0.70 + 0.34 |

The unified path saves 3.490 GB of resident reference projections on each target. It skips the Stage B Delta gradient graphs, common-input and signed-gradient collectives during training, matrix Delta reconstruction per training pool, and the dedicated parameter Delta calibration. Validation still streams 512 output rows at a time and broadcasts the reference input and reconstructed action once per matrix and pool. The largest reference slab is about 14.68 MB in BF16 and 29.36 MB in FP32. GPU peak allocation and throughput require measurement. Native forwards, indexed reconstruction, AuxK, collectives, Adam workspaces and checkpoint host staging may dominate the peak.

Full capacity qualification records per-owner CUDA allocated and reserved peaks, host process RSS and timing through verification and reload. Use 16 CPU cores and 256 GiB job RAM as a provisional request. CPU verification establishes no GPU capacity minimum. See [checkpoint peak estimates](../../llama_four_aspd/RESOURCE_REQUIREMENTS.md#memory-and-disk).

The observed B200 partition has 8 GPUs per node, 112 CPUs, 2,059,000 MiB advertised memory and a 14-day partition wall limit. The `thai` QoS reported a 31-day limit, so the partition bound is tighter. Neither value guarantees allocation or a lab policy exemption. The existing one-hour template is appropriate for small smoke checks only.

| Rate in accepted anchors/s | 101,056,512 anchors | Four GPU-hours |
|---:|---:|---:|
| 250 | 112.29 h | 449.14 |
| 500 | 56.14 h | 224.57 |
| 1,000 | 28.07 h | 112.29 |

These are planning scenarios before checkpoint, validation and queue overhead. The two-owner Gemma full-UAB pilot measured 5.288 s per sparse update at 8,192 anchors, about 1,549 anchors/s. This is a historical measurement on a different model and owner count. The future four-owner full-shape run establishes the rate budget. Use conservative measured interval durations and a measured checkpoint margin for actual walltime. [Historical pilot](../results/aspd_experiment_e_gemma4_em/uab_interface_pilot_results.md)
