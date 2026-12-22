# CPU validation

The combined inherited release and Experiment F regressions used CPU-only local execution and four Gloo owners. See the [annotated test suite](../../../tests/test_experiment_f_readiness.py), [production CPU trajectories](../../../tests/test_llama_four_production_cpu.py) and [original release evidence](../../llama_four_aspd/TESTING.md).

The first sandboxed distribution attempt could not open loopback sockets. Once allowed, the first end-to-end comparison exposed disagreement between logical physical IDs such as `L12.q` and textual names such as `12.q_proj` in the new preflight comparator. Receipt verification now derives IDs from the production registry. A subsequent run passed **71 tests, zero failures and zero skips** in 88.21 seconds.

The production CPU integration checks all dense/sparse stage limits, separate calibration, sparse initialization, interrupted records, walltime reserve stops, continuous and resumed trajectories, terminal DCP verification, checkpoint and snapshot read-only evaluation and the discovery index. Matched exposures, support digests, losses, model tensors, Adam tensors, frozen state, cursor and scheduler compare exactly in the synthetic integration. Independent historical/reference tests cover AuxK, ties, empty support, zero Delta, native orientations, optimizer gradients, and all 168 local PEFT matrices.

| Numerical comparison | Observed maximum |
|---|---:|
| Explicit FP64 rank-one vs indexed forward, absolute | 5.551e-17 |
| FP64 central finite difference, absolute | 9.931e-12 |
| Tiny BF16 forward, absolute | 3.741e-4 |
| FP32 owner comparison, absolute | 4.883e-4 |
| FP32 owner comparison, relative with denominator floor 1e-5 | 1.490e-3 |

The FP32 oracle uses per-value `rtol=6e-5, atol=6e-6` where applicable. Maxima span quantities with different scales. GPU NCCL, real 8B merge forwards and native behavioral generation, localization, and full-capacity qualification were not executed in this task.

## Final clean-export receipt

The implementation tree at `85de2115da0a39cf5aa60147766ecfdf7232bd12` passed **74 tests, zero failures and zero skips** in **78.91 seconds** from a fresh `git archive` export. The suite emitted 15 library and tiny-fixture warnings. CUDA was hidden. Four-owner Gloo loopback, replay identity, chained reconstruction on live physical inputs, full-run checkpoint inspection, and snapshot evaluation all passed. The numerical maxima in the table above were reproduced. Ruff, launcher syntax, all 59 relative review links, configuration hashes and the 18-command dry plan also passed.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 GLOO_SOCKET_IFNAME=lo \
  python -m pytest -q -s tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py \
    tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py \
    tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py \
    tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py \
    tests/test_experiment_f_readiness.py
```

## Independent-remediation clean-export receipt

Executable and scientific configuration tested at **1741dcd9e26d2cedbe59e7f10185d1115d3a0f50**. A fresh `git archive` export passed **118 CPU tests** in **77.97 seconds** with **0 failures, 0 skips, and 15 library/fixture warnings**. It ran the original release test files plus the new remediation file. Two superseded assertions that previously accepted incomplete behavior and partial GPU evidence were replaced by stricter fixture checks. The interim aggregate suite passed 114 tests. The initial Gloo integration detected an argparse flag shadowing error introduced during the edit, which was fixed before the clean run.

Linux x86_64, CPython 3.13.15, PyTorch 2.8.0+cu128 with CUDA hidden, Transformers 4.57.6, PEFT 0.18.1, tokenizers 0.22.2, safetensors 0.8.0, NumPy 2.5.3, pytest 9.1.1, Ruff 0.16.9. Environment GPU support was not exercised. Local Gloo sockets were approved for the four-owner CPU fixture.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 GLOO_SOCKET_IFNAME=lo \
  python -m pytest -q -s tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py \
    tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py \
    tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py \
    tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py \
    tests/test_experiment_f_readiness.py tests/test_experiment_f_remediation.py
```

The original FP32 per-value tolerance remained `rtol=6e-5, atol=6e-6`. Maxima repeated at **5.551e-17** FP64 rank-one forward absolute error, **9.931e-12** FP64 finite-difference absolute error, **3.741e-4** bounded BF16 forward absolute error, and **4.883e-4** FP32 distributed absolute and **1.490e-3** relative with denominator floor `1e-5`. Synthetic recovery reproduced the next optimizer update and compared state, cursor, support, immutable milestones and exact snapshot evaluation. Explicit owner admission failure propagated to all four CPU ranks. Torch/CUDA peak logic used mocked allocator readings. Active AuxK used the actual FP32 kernel with tiny decoders and no optimizer update.

Ruff lint/format, shell syntax, 84 relative review links, pinned configuration hashes and 18 dry-run commands passed on the tested export. The publication commit following the tested tree changes exactly this test report and `MATH_TO_CODE.md`. Its executable sources and scientific JSON are byte-identical to the tested tree. No GPU test or production workload is included in the 118-pass count.
