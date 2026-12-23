# Resource requirements

Run the estimator with the exact configuration under consideration. It derives tensor counts from the Llama physical registry, bank count, and bus and sparse dimensions. It needs no model weights.

```bash
python -m aspd.multimodel.llama_four estimate --config configs/llama_four_aspd/experiment_f/main100m.json
```

## Parameters at default capacity

| Tensor family | Per owner | Unique across owners |
|---|---:|---:|
| Frozen Llama | 8,030,261,248 | 32,121,044,992 |
| Private dense input adapters | 25,171,968 | 100,687,872 |
| Private dense output adapters | 25,231,360 | 100,925,440 |
| Shared dense trunks | 151,093,248 | 151,093,248 |
| Total trainable in Stage A | 201,496,576 | **352,706,560** |
| Shared sparse readouts | 201,342,976 | 201,342,976 |
| Private activation decoders | 536,936,448 | 2,147,745,792 |
| Private physical factors | 5,368,709,120 | 21,474,836,480 |
| Total trainable in Stage B | 6,106,988,544 | **23,823,925,248** |

Each owner stores 524,290 bytes of fixed normalization buffers and flags and 131,072 bytes of Stage B feature ages. The source manifest contains 17.066 GB of weights (16.061 GB backbone and approximately 1.005 GB adapters). Loaded BF16 native parameters occupy 16.061 GB per rank. The unified run streams reference projections only during validation and holds no resident copies on target owners. Shared parameter counts count each tensor once, while weights, optimizer states and gradients have physical replicas per owner.

## Memory and disk

| Allocation at C=8,192 | Stage A per target rank | Stage B per target rank |
|---|---:|---:|
| Frozen BF16 native weights | 16.061 GB | 16.061 GB |
| FP32 trainable weights, serving as master weights | 0.806 GB | 24.428 GB |
| FP32 gradients | 0.806 GB | 24.428 GB |
| Adam first and second moments | 1.612 GB | 48.856 GB |
| Frozen trained bus and normalization | included in Stage A weights | 0.807 GB |
| Persistent model and update subtotal | 19.284 GB / 17.96 GiB | 114.579 GB / 106.71 GiB |
| Retained native capture at a 2,048-anchor pool | up to 2.953 GB | up to 2.953 GB |

Both stages need one native forward’s temporary activations. The native capture groups at most 16 documents per forward at sequence cap 512. Source activation tensors, attention workspace and padded token counts depend on document lengths and the SDPA backend. Stage A additionally retains cross-decodes and their autograd tensors, with a 16.8 MB FP32 logits array per in-pool InfoNCE pair. Allow several GB per bank for dense normalization, private adapter intermediates, collective gradients and native predictions. Stage B one-matrix indexed temporaries depend on (A K d). A full 65,536-pair gather at width 14,336 is 3.76 GB in FP32 for **one** tensor. Budget multiple such tensors for gather/weighted-write/backward overlap. FP32 Adam may allocate a transient tensor the size of the largest factor or decoder. The estimator also reports approximately 0.705 GB gate/intermediate sizing and 0.336 GB illustrative single-pool collective workspace. SQLite reads a pool synchronously, with no queue of prefetched GPU pools. Allow at least 10–16 GiB for CUDA, NCCL, allocator fragmentation and other transients during initial admission. Peak device memory requires the real preflight.

| Capacity | Stage B target persistent GB / GiB | Full recovery GB / GiB | Model-only GB / GiB | Two recovery slots GB / GiB |
|---|---:|---:|---:|---:|
| 2,048 | 41.30 / 38.46 | 76.51 / 71.26 | 27.65 / 25.76 | 153.02 / 142.51 |
| 4,096 | 65.72 / 61.21 | 149.80 / 139.51 | 52.08 / 48.50 | 299.59 / 279.01 |
| 8,192 | 114.58 / 106.71 | 296.36 / 276.01 | 100.94 / 94.00 | 592.72 / 552.01 |

Stage A full checkpoint payload is 9.67 GB / 9.01 GiB. The estimator adds 1 MiB per owner to each checkpoint slot for metadata. The terminal snapshot is written after the final full checkpoint has been verified and its predecessor pruned. The peak of one fresh run is the larger of Stage A replacement, Stage B replacement with Stage A retained, and final snapshot staging with one full checkpoint per stage.

| Calculated checkpoint plan | Peak or retained storage |
|---|---:|
| Reduced C=2,048 single-trajectory peak with reserve | 179.89 GB |
| Reduced continuous trajectory retained through restart testing | 86.19 GB |
| Reduced combined preflight peak with reserve | **266.09 GB / 247.81 GiB** |
| Production C=8,192 single-trajectory peak with reserve, including optional terminal snapshot phase | **619.59 GB / 577.04 GiB** |
| Production retained Stage A, Stage B and one model-only snapshot | 406.99 GB |
| Main peak with 25M and 100M snapshots retained | **720.53 GB / 671.05 GiB** |

Reserve is 16 GiB. The combined preflight estimates both runs before model verification and still runs the per-write safety checks. Its combined plan adds the first trajectory's retained files to the second trajectory's peak. Add model download space, the measured prepared corpus, logs and other allocations to the checkpoint requirement. Admission counts all declared project roots, de-duplicates hardlinks, and checks filesystem free space and the actual destination project quota on Lustre. Supply repeated `--storage-root` options and the required `--lustre-project-id`. The 1 TB ceiling is separate from filesystem and group limits. To check without accessing an accelerator, use `estimate --combined-preflight --run-dir ... --storage-root ...`. The reduced and full configurations have analytically estimated target-owner persistent memory of 41.30 GB and 114.58 GB in Stage B. No peak runtime CUDA memory or experimentally verified GPU minimum is available.

## Device choices

| Visible GPUs | Implemented placement | C=8,192 memory feasibility | Practical recommendation and status |
|---|---|---|---|
| 1 | Unsupported for four-owner training | Four resident copies exceed capacity | No offload implementation. One device can run adapter verification if memory permits. |
| 2 | Unsupported | Approximately 229 GB persistent per paired target device before overhead | Requires a new sharded/offload design. |
| 4 × A100/H100 80 GB | Supported rank map | Default persistent memory exceeds capacity | Reduced C=2,048 smoke candidate. C=4,096 needs a separate memory preflight and may have insufficient temporary headroom. |
| 4 × H200 141 GB | Supported rank map | Approximately 26 GB nominal margin before transient allocations | Marginal at C=8,192. Measure peaks on role-specific workloads. |
| 4 × B200 180 GB | Supported rank map | Approximately 65 GB nominal margin before transients | Recommended full-capacity starting point. GPU verification pending. |
| 8 | Four owners can run on a visible subset of four | Additional devices outside the visible subset supply no capacity | Eight-rank execution, sharding and data parallelism are outside this implementation. |

The tested CPU numerical path uses four local Gloo processes with one CPU thread each. Allow four CPU cores and 8–16 GB host RAM for the example and tests. The suggested GPU entry allocation uses 16 CPU cores and 128 GB host RAM; 24–32 cores and 192–256 GB are sensible when preparing or loading data alongside model checks. Run the weighting and checksum workload on shared local or node-visible fast storage. Prefer NVLink/NVSwitch with full peer reachability. On held-out pools, the Delta diagnostic exchanges reference inputs, reference predictions and bounded weight slabs for each matrix. It does not exchange derivatives. Parameter inventory, optimizer slot sizes and recovery peak remain unchanged. Both Stage A and B avoid the old 3.490 GB of resident selected reference weights on each target. The reduced and full-capacity receipts will measure representative sparse and validation peaks before any production decision.

## Planning runtime

These scenarios assume 600–1,200 accepted sparse anchors/s on **four** GPUs. They are sensitivity estimates, not measured Llama rates. They omit Stage A, checkpoint I/O, validation and queue time.

| Sparse exposure target | Wall-clock hours | GPU-hours |
|---|---:|---:|
| 10M | 2.3–4.6 | 9.3–18.5 |
| 50M | 11.6–23.1 | 46.3–92.6 |
| 100M | 23.1–46.3 | 92.6–185.2 |
| 500M | 115.7–231.5 | 463.0–925.9 |

Use actual mentor preflight and checkpoint measurements to set allocation sizes and continuation windows. Lower-capacity configurations change the scientific dictionary capacity and should be recorded as separate experiments.
