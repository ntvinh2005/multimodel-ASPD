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
