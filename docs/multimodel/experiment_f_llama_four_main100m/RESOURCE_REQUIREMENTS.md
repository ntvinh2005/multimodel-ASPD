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
| Reference matrices retained on a target | 3.49 | 3.49 |
| Trainable parameters | 0.806 | 24.43 |
| Training gradients when allocated | 0.806 | 24.43 |
| Adam moments | 1.612 | 48.86 |
| Frozen Stage A interface after transition | 0 | 0.807 |
| Ages | 0 | 0.00013 |
| Target subtotal including gradients | 22.77 (21.21 GiB) | 118.07 (109.96 GiB) |
| Retained pool captures | up to 2.95 | up to 2.95 |
| Illustrative gate/workspace plus communication buffers | unbudgeted dense gathering and InfoNCE temporaries | 0.70 + 0.34 |

The 118.07 GB baseline has no allowance for native 16-document forwards, NCCL allocator behavior, matrix reconstruction broadcasts and indexed autograd tiles, two temporary factor-gradient sets, activation/AuxK GEMMs, saved optimizer tensor views or a full checkpoint's host-side work. One FP32 largest projection-sized tensor is 0.235 GB. Delta action may create multiple such tensors transiently. Dense gathered native predictions, logits, and InfoNCE 2,048² matrices have distinct lifetimes. PEFT verification and localization use separate allocations, with CPU staging for one exact backup of both models' selected projections. No Llama GPU peaks, throughput or checkpoint latencies were measured in this review. Four B200 180 GB cards are plausible and need measurement. Four A100/H100 80 GB cards fail the default per-owner sum. Four H200 141 GB cards have a small analytical margin and need full-capacity qualification before use.

The future full stage records per-owner CUDA allocated/reserved peaks and host process RSS, then checks terminal load/readback. Timing groups cover native capture, reconstruction with and without the physical gradient probe, shared gradient synchronization with Adam, calibration, and verified checkpoint I/O. The shared-gradient phase includes communication. Isolated NCCL attribution and allocator snapshots remain follow-up profiling checks. Use 16 CPU cores and 256 GiB job RAM as provisional launch settings, subject to measured aggregate memory. This is a resource request, not a minimum. Host page cache, storage buffering and per-owner process RSS need separate inspection.

The observed B200 partition has 8 GPUs per node, 112 CPUs, 2,059,000 MiB advertised memory and a 14-day partition wall limit. The `thai` QoS reported a 31-day limit, so the partition bound is tighter. Neither value guarantees allocation or a lab policy exemption. The existing one-hour template is appropriate for small smoke checks only.

| Rate in accepted anchors/s | 101,056,512 anchors | Four GPU-hours |
|---:|---:|---:|
| 250 | 112.29 h | 449.14 |
| 500 | 56.14 h | 224.57 |
| 1,000 | 28.07 h | 112.29 |

These are planning scenarios before checkpoint, validation and queue overhead. The two-owner Gemma full-UAB pilot measured 5.288 s per sparse update at 8,192 anchors, about 1,549 anchors/s. This is a historical measurement on a different model and owner count. The future four-owner full-shape run establishes the rate budget. Use conservative measured interval durations and a measured checkpoint margin for actual walltime. [Historical pilot](../results/aspd_experiment_e_gemma4_em/uab_interface_pilot_results.md)
