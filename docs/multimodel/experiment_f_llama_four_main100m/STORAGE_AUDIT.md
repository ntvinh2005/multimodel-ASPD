# Storage audit

Read-only allocated-byte audit on 2026-12-22 UTC:

| Root or limit | Bytes |
|---|---:|
| Shared Multimodel ASPD root | 822,155,014,144 |
| Separate historical ASPD root | 58,643,673,088 |
| Combined charged project usage | 880,798,687,232 |
| Project policy ceiling | 1,000,000,000,000 |
| Policy headroom before new run | 119,201,312,768 |
| Filesystem free at audit | 1,342,485,590,016 |
| Lustre project 685 headroom at audit | 1,165,081,321,472 |

The personal Multimodel ASPD location is a symlink to the shared root and is counted once. The shared root includes roughly 601.99 GB under the work tree and 25.09 GB in the cache. The group has more enforced quota headroom than this experiment's local project policy. Re-run the checks at launch, including all storage roots, other jobs and incomplete staging. The previous 979.79 GB value is historical.

| Schedule, assuming a fresh output and no new corpus or download | Additional peak incl. 16 GiB reserve | Deficit vs audited policy headroom |
|---|---:|---:|
| Reduced single trajectory | 179.89 GB | 60.69 GB |
| Reduced continuous plus restart | 266.09 GB | 146.88 GB |
| Full-capacity qualification, single run | 619.59 GB | 500.39 GB |
| Main 100M rolling checkpoint, optional final snapshot | 619.59 GB | 500.39 GB |
| Main retaining every 10M/25M/50M/100M model-only snapshot | 922.42 GB | 803.22 GB |

The schedule uses 9.678 GB per dense slot, 296.366 GB per sparse recovery slot, 100.943 GB per model-only snapshot and 17.180 GB reserve. The combined reduced run retains 86.195 GB after the first trajectory. For four analysis snapshots the peak includes three already retained exports plus an atomic sparse replacement. Interrupted staging and historical experiments are counted as existing usage and can consume additional headroom. If reduced and full-shape qualification runs are retained before production, budget their measured retained checkpoints on top of the main peak. No hardlink savings are claimed. The budgeted 1 MiB per owner covers checkpoint metadata and is rechecked per write.

The local base metadata and three adapters exist. The four pinned base shards, totalling **16.06 GB**, are absent at that snapshot location and would need a verified cache or approved acquisition. The sample corpus extrapolates to about 10.8 GB of aligned SQLite payload, with acquisition, input JSONL and SQLite transactions additional. The production builder enforces a configured database budget and admits two such allocations before building.

Use the approved project limit and a dedicated admitted allocation large enough for the full schedule, or separately review which inactive training payloads may be retired after reproducibility review. Work-tree artifacts, active recovery checkpoints, the previously published Gemma UAB checkpoint, raw scientific evidence and shared caches must remain protected. Exporting only the final model-only analysis snapshot saves three complete analysis exports while retaining milestone metrics. Shorter stages alone do not reduce the sparse atomic-replacement requirement. [Storage implementation](../../../aspd/multimodel/llama_four/storage.py)
