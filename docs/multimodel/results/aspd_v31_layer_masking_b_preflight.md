# Experiment B · Paired GPU preflight

**Preflight PASS** on both arms. Both jobs completed on December 6, 2026, on three NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs per job. The pinned execution commit is `efb8d853d4f87bc15d68d6ced6599d45c8a66315`. The two jobs ran sequentially with B1 depending on successful completion of B0.

| Arm | Slurm job | Elapsed | Accepted optimizer steps | Accepted aligned exposures | Resume | Largest reserved GPU memory |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| B0, no masking | 54475489 | 7 min 07 s | 4 | 32,768 | Bitwise exact | 83.54 GB |
| B1, 5% masking | 54475490 | 4 min 50 s | 4 | 32,768 | Bitwise exact | 83.46 GB |

The production paired-preflight verifier passed against both raw reports. The initialization hashes and ordered accepted-anchor hashes match between arms. Frozen native-weight hashes remained stable. Within each arm, the three ranks agreed on shared BatchTopK support. The step-3 recovery checkpoint restored the data sequence and Adam state. The uninterrupted and replayed step-4 state hashes agree on all three ranks. B0 masked zero eligible entries. B1 masked 4.966% for Gemma, 5.067% for SmolLM2 and 4.981% for Granite.

The checkpoint COMPLETE seals and the SHA-256 entries for DCP metadata, rank sidecars and both recovery databases verified after completion. The two sealed preflight checkpoints are about 127.27 GB each. The preflight directories occupy 254.58 GB together. Slurm accounting totals 0.598 allocated GPU-hours and 1.593 allocated CPU-hours. The runs used eight allocated CPU cores and requested 96 GiB host memory per job. The declared storage limit of 1.10 TB applied to the preflight jobs.

The four optimizer steps qualify the engineering preflight. The planned 100,007,936-exposure training comparison is still pending a production checkpoint-retention plan within the authorized storage budget. This report contains no held-out interpretability result. Both preflight checkpoints remain in their original HPC paths.

[Experiment design](aspd_v31_layer_masking_b.md) · [Raw preflight reports, manifests and accounting](aspd_v31_layer_masking_b_preflight_assets) · [SHA-256 checksums](aspd_v31_layer_masking_b_preflight_assets/SHA256SUMS)
