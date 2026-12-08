# Experiment C main continuation recovery

The target is 61,036 cumulative optimizer steps and 500,006,912 unique aligned anchors. The last verified recovery checkpoint at the first interruption is step 500, with 4,096,000 unique aligned anchors. Its manifest SHA-256 is `b40a5ac0f2711c2618a0f84dcf74eac31ee0d22def6f96217b7f003dd7ce9384`.

## First interrupted continuation

Slurm job 54688965 resumed step 500 on two B200 GPUs and targeted the internal 10M health milestone at step 1,221. It logged 636 cumulative steps and 5,210,112 unique accepted aligned anchors before both ranks ran out of GPU memory in activation-loss backpropagation. Each rank requested another 16.06 GiB with about 15.6 GiB free. The job exited `1:0` before reaching its first scheduled full checkpoint write. Its logs and exposure ledgers are retained.

## AuxK numerical and memory canary

The candidate computes AuxK with a FP32 matrix multiplication over the same dead-feature columns. It preserves the original TopK and masks gradient contributions for zero scores because indexed decoding excludes those writes. The clean source computation, activation targets, shared BatchTopK, reconstruction losses, and physical factor gradients use their original paths.

Slurm job 54692572 completed a deterministic synthetic canary on one B200 using 2,048 anchors, 8,192 features, and a 2,048-wide activation decoder. The 2,715 dead features matched an observed late diagnostic in the bounded pilot. The reference and candidate use identical synthetic inputs.

| Metric | Measured result |
|---|---:|
| AuxK loss relative error | 9.75e-8 |
| Score-gradient relative L2 error | 7.91e-7 |
| Decoder-gradient relative L2 error | 1.22e-7 |
| Indexed peak allocated memory | 91.36 GB |
| FP32 GEMM peak allocated memory | 0.789 GB |
| Indexed median forward and backward time | 115.53 ms |
| FP32 GEMM median forward and backward time | 6.77 ms |

The numerical cutoff was 1e-5. These timings and memory measurements cover the synthetic AuxK calculation. The first native-pool parity job 54692937 used both source models and the step-500 checkpoint under the trainer's BF16 autocast context, with no optimizer updates. Peak allocation without Adam fell from 128.40 GB to 43.20 GB, and maximum per-loss relative error was 1.28e-7. Decoder-gradient relative error reached 2.41e-4 and exceeded the 1e-5 cutoff. The backend was held out of training. The next canary explicitly evaluates the GEMM backward in FP32 inside the trainer's ambient autocast context, with the same cutoffs.

The measured synthetic report is stored in the Experiment C output root at `engineering/job_54692572/auxk_backends.json`. Its SHA-256 is `050646b40274b033dd4b9c755aaab3da5e07d25910387f4deff37f92ba9b72b5`. The first continuation log is `logs/aspd-c-olmo-training-54688965.out` under the project root.

The CPU regressions for Experiment C and the AuxK gradient test passed with 52 tests. One sandboxed attempt hit the socket restriction when Gloo initialized. The permitted rerun included the two-rank test.

## Verified FP32 backend and resumed training

The corrected synthetic job 54694338 and native-pool job 54694339 both exited `0:0`. The native replay used a shared 2,048-anchor validation pool, two B200 owners, and the same step-500 checkpoint. It exercised the actual activation and internal loss calls without allocating Adam or taking optimizer steps.

| Native-pool metric | Reference | MilSub |
|---|---:|---:|
| Maximum per-loss relative error | 1.28e-7 | 0 |
| Maximum decoder-gradient relative L2 error | 2.09e-8 | 2.15e-8 |
| Maximum encoder-gradient relative L2 error | 5.99e-4 | 5.93e-4 |
| Indexed peak allocation | 128.40 GB | 128.40 GB |
| FP32 AuxK peak allocation | 42.90 GB | 42.90 GB |
| Indexed pool forward and backward time | 4.041 s | 4.038 s |
| FP32 AuxK pool forward and backward time | 1.419 s | 1.413 s |

The original canary criteria applied, with loss and direct decoder error at most 1e-5 and encoder-gradient error at most 5e-3 under BF16 autocast. The measurements cover one validation pool and exclude training throughput and Adam memory. The native result is `evaluation/job_54694339/validation.json`, SHA-256 `9e4cbbeaea192070e6363bcb79533618642099f192a8c311ec851e9b704e3704`.

Slurm allocated two B200 GPUs to continuation job 54694715 on December 8, 2026. It uses commit `9832ae38d96ded587154ae7d5997991860ef7876` and restores the step-500 checkpoint with the admitted FP32 AuxK backend. Its cumulative target is step 1,221, or 10,002,432 anchors. The stage admission measured 822.41 GB in project usage and projected a 941.51 GB peak under the 1 TB ceiling. Job 54694729 is queued to measure validation FVU after the checkpoint is complete. CPU job 54689907 is preparing the byte-prefix-preserving corpus extension for the 500M target.
