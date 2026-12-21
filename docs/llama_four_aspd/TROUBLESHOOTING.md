# Troubleshooting

| Symptom | Check |
|---|---|
| Gloo rejects a local address | Allow localhost sockets and use the loopback interface appropriate to the host. For Linux, `GLOO_SOCKET_IFNAME=lo` is a useful local example. |
| Four CUDA devices are missing | Spawn four owners on a single node with exactly four visible devices. The launcher does not provision GPUs. |
| Snapshot or adapter verification fails | Recover the immutable files in the source manifest and verify the cache or snapshot directory. Check access terms and PEFT version. |
| Calibration fails | Inspect native Delta energy and gradient norms. Ensure the scientific corpus has varied contexts and all matrix identities match. An zero gradient for resolved native energy is a diagnostic failure. |
| FVU is nonfinite | Review target energy and pool construction before changing any objective. Degenerate target variance is an explicit failure. |
| Sparse memory exceeds device size | Inspect activation, matrix capture, index expansion, optimizer state and DCP writes. Use the separate reduced configuration to localize the failure. |
| No valid recovery checkpoint | Check every rank shard, manifest and marker. A model-only checkpoint can evaluate but cannot continue training. |
| Dataset capacity error | Expand an identically documented corpus before starting the run, or choose a smaller fixed exposure target. Mixture proportions remain exact. |
| Bootstrap or behavioral conclusions appear too strong | Review the historical judge-calibration miss, sampling uncertainty, and held-out cohorts. |

If a CUDA kernel does not support deterministic mode, record its stack trace and environment before changing the runtime. A backend change requires numerical and resume parity evidence.
