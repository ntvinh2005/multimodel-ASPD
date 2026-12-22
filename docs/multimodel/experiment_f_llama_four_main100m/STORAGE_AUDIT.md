# Read-only storage audit

The shared Multimodel ASPD root used 822,165,258,240 allocated bytes. The separate historical ASPD root used 58,643,673,088 bytes. The matched roots total **880.809 GB (820.32 GiB)**. The personal project symlink is not a second copy. The project policy ceiling is **1,000 GB (931.32 GiB)**, leaving **119.191 GB (111.01 GiB)**. Read-only filesystem free space was **1,342.480 GB**. Lustre project 685's reported quota headroom was **1,165.070 GB**. These are different constraints. Use the strictest applicable admission result and remeasure at execution.

| Additional capacity, 16 GiB reserve included | GB | GiB | Shortfall vs policy headroom, GB |
|---|---:|---:|---:|
| Reduced qualification, both trajectories | 266.086 | 247.81 | 146.895 |
| Full-capacity qualification alone | 619.590 | 577.04 | 500.399 |
| Full-capacity qualification with both reduced recovery trajectories retained | 791.980 | 737.59 | 672.789 |
| Main 100M, with 25M and 100M retained snapshots | 720.533 | 671.05 | 601.342 |
| Main 100M with retained reduced and full qualification artifacts | 1,299.909 | 1,210.63 | 1,180.718 |

The estimator includes one completed Stage A slot (9.678 GB), sparse recovery (296.366 GB per slot, FP32 trainable tensors plus two moments and frozen interface), model-only snapshot (100.943 GB per slot), serialization metadata and separate staging. The 25M snapshot overlaps one later replacement write. The 100M snapshot is written after the replacement has fully verified and its predecessor has rotated. Both reduced run closures retain 172.389 GB together. Full qualification closure retains 406.987 GB with its measured snapshot. Orphaned interrupted stages stay charged while they exist. The figures use the actual tensor registry and verified-rotation schedule. All peaks are analytical.

Provision another 16.06 GB for the absent pinned native BF16 base shards if a verified cache is unavailable. The existing native-tokenizer sample estimates about 10.8 GB of aligned corpus data in isolation, with additional source archives, manifests, transactional staging and external deduplication. The corpus builder checks a reviewed database limit and a two-slot staging allowance. This audit cannot certify production capacity. Establish capacity for all retained phases and their artifacts before choosing storage or retention options. No storage change or deletion was performed. [Estimator and storage gate](../../../aspd/multimodel/llama_four/storage.py)

These figures describe the prior cluster inspection. No new cluster access was used for the Windows review. Recheck both quota and allocated usage before any later execution. For scale, adding the provisional 16.06 GB missing shards and two 10.8 GB corpus slots to the retained-phase estimate gives 1,337.569 GB (1,245.71 GiB) before extra inputs, logs or orphaned staging. This scenario is illustrative. Production corpus size and temporary acquisition space remain unmeasured.
