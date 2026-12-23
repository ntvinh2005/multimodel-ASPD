# CPU verification report

## Unified mentor handoff

Tested executable commit `ef2161e0470d5a4a4ac4e89ea357e17065f8d585` in a clean Git export. The documentation follow-up does not change executable source, tests, dependencies or scientific configurations.

**179 passed, 0 failed, 0 skipped in 156.93 s.** The suite includes all 164 earlier checks, two additional unified Gloo cases and thirteen focused unified regressions. The 23 warnings came from local PEFT fixtures, multiprocessing fork and CPU distributed-checkpoint/Torch storage APIs. Native 8B, NCCL, production GPU memory and throughput were not run.

- Environment: Linux 5.14 x86_64 with glibc 2.34, Python 3.13.15, PyTorch 2.8.0, Transformers 4.57.6, PEFT 0.18.1, pytest 9.1.1 and NumPy 2.5.3. CUDA was hidden. Gloo used loopback and one thread per process.
- Independent dense oracle: max FP64 rank-one forward error `5.551e-17` and central finite-difference error `1.243e-11`. FP64 forward checks use `rtol=1e-14, atol=1e-14`. The BF16 CPU indexed-kernel absolute error was `3.983e-3` against the existing `0.02` bound.
- Unified continuous activation finite difference: max absolute error `8.275e-9` against `5e-7`, with unchanged support under perturbation. Inactive scores receive zero gradient in the test.
- Four-owner independent comparisons: unified max absolute error `2.441e-4` and relative error `2.980e-3` with denominator floor `1e-5`. Legacy maxima were `4.883e-4` and `1.490e-3`. Assertions used `rtol=6e-5, atol=6e-6` elementwise. Absolute and relative maxima need not be on the same tensor entry.
- Continuous versus resumed: exact parameter, Adam, scheduler and cursor equality. Metrics, gates, inputs and lineage match across four owners. The tests exercise Stage A terminal, zero-update sparse initialization, torn JSONL repair, walltime interruption, model-only load, wrong-variant rejection and checkpoint-bound Workbench export.
- Delta: the oracle constructs dense rank-one actions on the identical reference matrix inputs and independently compares all selected matrices. Unified optimized updates are exercised with legacy Delta and calibration helpers patched to fail if called. Held-out Delta preserves parameters, gradient buffers, ages and optimizer state.
- Clean clone Quickstart: 2 dense updates, 3 sparse updates, 60 accepted exposures, one verified snapshot, and no parameter Delta calibration file. The 17-entry Slurm dry plan prints directly from Stage A to sparse milestone 1,221 and includes snapshot flags at 3,052 and 12,208. No Slurm command was executed. The clean-source runs reused the available Python environment rather than installing dependencies again.

Command executed from the Git export:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 GLOO_SOCKET_IFNAME=lo \
  python -m pytest -q -s -ra \
  tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py \
  tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py \
  tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py \
  tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py \
  tests/test_llama_em_screen.py \
  tests/test_experiment_f_{readiness,remediation,behavior_final,production_gate,qualification_storage,unified}.py
```

## Historical review receipts

## Follow-up verification on Windows

**126 unique CPU tests passed, zero unresolved failures, zero skips** on a clean Git export of `212feabee5b4da608a1f9333f4578a780142b3bd`. This is the union of the complete run and a targeted rerun on unchanged files. The first invocation took 565.60 s with 125 passes, one failure, zero skips and six warnings. Windows could not launch GNU stat from the synthetic storage test. Adding the existing Git for Windows tools to the process PATH and rerunning the entire affected file took 14.73 s, with 19 passes, zero failures, zero skips and one warning. Total pytest time 580.33 s. Eighteen repeated passes are counted once. No GPU run was performed.

Two previous local exports were superseded during integration and stopped, first after the remote branch advanced, then to add the missing held-out probes. Their results are excluded. No results from those trees or the previous Linux report are added to this count.

Windows build 26300, CPython 3.11.5, CPU PyTorch 2.12.0, Transformers 4.57.6, PEFT 0.18.1, tokenizers 0.22.2, safetensors 0.7.0, NumPy 1.24.3, pytest 7.4.0, Ruff 0.17.8, psutil 5.9.0. The isolated Python environment was first on PATH. TEMP and TMP pointed to a fresh directory on the workspace volume. PYTHONPATH was dot and bytecode writes were disabled. Commands below use PowerShell from the checkout and a new destination.

```powershell
git archive -o ../f-clean-212feab.zip 212feabee5b4da608a1f9333f4578a780142b3bd
python -m zipfile -e ../f-clean-212feab.zip ../f-clean-212feab
Set-Location ../f-clean-212feab
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'
$env:ASPD_RUN_GLOO='1'
$env:USE_LIBUV='0'
$env:PYTHONPATH='.'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=(New-Item -ItemType Directory -Path ../ft-212feab).FullName
$env:TMP=$env:TEMP
python -m pytest --basetemp "$env:TEMP/run" -q -s tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py tests/test_experiment_f_readiness.py tests/test_experiment_f_remediation.py --tb=short
$env:PATH+=';C:/Program Files/Git/usr/bin'
python -m pytest -q -s tests/test_llama_four_release_audit.py --tb=short
```

The four-owner Gloo tests used Win32 spawn and loopback. exFAT lacks hard links, so the allocation test models a shared inode on unsupported filesystems. The quota test mocks Lustre capacity. No real cluster storage, NCCL, PEFT production model, or behavioral measurement was qualified. File flushes and verified replacement were tested without POSIX directory fsync. The warning stream includes library-level DCP, PEFT and distributed deprecation messages. Rank-local DCP runs in single-process mode inside each distributed worker.

| Comparison | Maximum measured | Check |
|---|---:|---|
| FP64 rank-one forward absolute | 5.551e-17 | rtol and atol 1e-14 |
| FP64 finite-difference absolute | 3.947e-12 | below 1e-9 at step 1e-6 |
| BF16 bounded forward absolute | 3.741e-4 | absolute error below 0.02 |
| FP32 distributed absolute | 4.883e-4 | per-element atol 6e-6 plus rtol 6e-5 |
| FP32 distributed relative, denominator floor 1e-5 | 1.711e-3 | descriptive maximum on a separate scale |

The distributed maxima need not occur on the same entry. The acceptance condition is applied to each value. No tolerance was relaxed. This revision tests both UAB banks and all 56 physical matrix diagnostics per owner during explicit synthetic evaluation. The later publication commit changes review documentation only. The complete difference is available by comparing this tested SHA with the published tip.

## Earlier evidence retained for provenance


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

## Final behavioral-remediation clean-export receipt

The executable tree at **61c46cf16d120a7b07c73b19f32812a98ef4c235** passed **140 tests, 0 failures, 0 skips, 15 warnings** in **92.17 seconds** from a fresh Git archive. The suite consists of the previous 118 tests plus 22 focused behavioral cases. CUDA was hidden. The distributed cases used CPU Gloo. Linux x86_64, Python 3.13.15, PyTorch 2.8.0, Transformers 4.57.6, PEFT 0.18.1, NumPy 2.5.3, safetensors 0.8.0, pytest 9.1.1 and Ruff 0.16.9.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 GLOO_SOCKET_IFNAME=lo \
  python -m pytest -q -s tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py \
    tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py \
    tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py \
    tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py \
    tests/test_experiment_f_readiness.py tests/test_experiment_f_remediation.py \
    tests/test_experiment_f_behavior_final.py
```

The first clean-export run had 139 passes and one failure because an inherited synthetic behavior fixture omitted response text. The fixture now includes text and retains its original pairing and calibration assertions; response archives require text. The numerical maxima remained FP64 rank-one forward 5.551e-17 and central finite differences 9.931e-12 absolute, bounded BF16 forward 3.741e-4 absolute, and FP32 distributed 4.883e-4 absolute and 1.490e-3 relative with denominator floor 1e-5. Existing tolerances were retained.

The synthetic asymmetric annotation example is now rejected. Complete identical classifications yield exactly zero paired OOD excess; complete differing classifications still yield a real paired signal at the same numerical EM rate. The tests also exercise ambiguity bounds, current measurement identities, raw judge attempts, incomplete scoring, paired family diagnostics, joint target admission, and interrupted/resumed atomic generation batches with synthetic responses. The statistical receipt was reproduced byte for byte. Ruff, launcher syntax, behavioral CLI help and 115 relative review links passed. GPU generation, judge inference, real native merge verification, and semantic prompt review remain unexecuted. The publication commit after the tested tree changes only this Markdown test report.

### Verification after integrating the advanced remote branch

The three remote commits through `fb41a40e0f9b668a05230c1ae14c11377c0504b8` arrived during this audit. The rebased tree preserves their localization, GPU-receipt, corpus-admission and held-out diagnostic changes. The same complete CPU suite above on a fresh Git archive at **db2112d67ac1421a66009130ba7b0e66fa42e4f8** passed **148 tests, 0 failures, 0 skips, 15 warnings in 91.54 seconds**. The eight additional tests come from the advanced remote branch. FP64, BF16 and FP32 numerical maxima were identical to the preceding run. Ruff, shell syntax, 115 review links and the byte-for-byte power receipt were rechecked. The following publication commit adds only this verification paragraph. The behavior task leaves the integrated base's training runtime and scientific configuration intact.

## Production-readiness behavioral and exploratory admission changes

The clean export of `2cd2645893af027db3736d75dd7f2dd54a9f4a1a` passed **155 CPU tests, zero failures, zero skips**, with 15 library/fixture warnings in **134.25 seconds**. The command above ran unchanged with the additional `tests/test_experiment_f_production_gate.py` file and four local Gloo ranks where applicable. The maxima were FP64 reconstruction 5.551e-17 absolute, FP64 central finite difference 9.931e-12 absolute, bounded BF16 forward 3.741e-4 absolute, and FP32 distributed 4.883e-4 absolute or 1.490e-3 relative with a 1e-5 denominator floor. No existing tolerance changed.

The new tests reproduce grouping-dependent qualification, sample blinded numerical negatives without changing the primary endpoint, reject exploratory/confirmatory contract substitution and reject unusable main calibration coefficients. The unchanged stage, sparse support, gradient, recovery and export tests cover the same numerical training objectives. CPU tests neither certify CUDA/NCCL nor measure main-scale throughput.
