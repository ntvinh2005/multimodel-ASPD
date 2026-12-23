# Mentor handoff audit

The source was the remote Experiment F head
`3ed702886bbee3d959d093c79ea0b6bb8c0aaf86`. The earlier release
`3cb7c6a40802281a0e8af93989a807de2b5f07d1` and the separate two-owner
implementation were excluded from this handoff. The four-model scientific
configuration and source manifest are byte-identical to the source.

## Findings and corrections

| Finding | Verification and resolution |
|---|---|
| Exploratory admission permitted a substituted source manifest | The source-version guard accepted the usual settings with the Finance revision changed. Production and exploratory admission now require the pinned source manifest digest. |
| Sparse admission treated the presence of calibration JSON as a completed dense predecessor | Stage B could enter the dense loop with a partial Stage A recovery and an unrelated calibration file. Calibration and sparse admission now require the verified terminal Stage A checkpoint. Sparse admission verifies the separate calibration binding before loading native models or updating anything. |
| Resume accepted incorrect domain positions with a plausible exposure counter | An offset reset could replay anchors while preserving the total count. Restore now derives consumed counts from the exact mixture and cross-checks each position against the corpus's ordered document records. |
| A usable walltime reserve could leave unsaved updates behind | The loop stopped before the next update with time remaining for a write. It now commits the latest eligible update before reporting interruption, reserves validation time ahead of validated updates, and leaves incomplete validation uncommitted. Reduced qualification inherits the allocation deadline. |
| Confirmatory review tied native behavior to the eventual training window | An independently confirmed different window would invalidate already-qualified native behavior despite identical effective weights and execution. The original immutable generation config can now be supplied as evidence if the only resolved setting that changed is the layer window. Native and CUDA qualification remain tied to the final window. |
| Older documentation used rejected runtime paths | Exact documented commands now reference the Experiment F configs, explicit checkpoint selection, review contract and maintained localization interface. The dry plan accepts mentor partition, GRES label and CPU QoS. |
| Rank-one error measurements varied by pytest order | The FP64/BF16 test fixed the input generator while the factors still used global RNG state. Factor initialization now has a local, fixed seed. Existing error tolerances are unchanged. |

The CPU review command prints or checks the exact admission bindings. A draft
contains neither a reviewer decision nor execution evidence. Existing strict
behavioral, localization, GPU, corpus and storage checks remain in force.

## Mathematical and engineering review

- The native registry preserves Q/K/V on PRE and O/Gate/Up/Down on MID. The hooks
  distinguish grounding residuals from each projection's exact input. PEFT
  fixtures cover unequal GQA dimensions, rsLoRA merging, and the complete
  per-layer projection inventory. The arithmetic check separates expected
  BF16 rounding from mismatched merge arithmetic.
- The reviewed Stage A averages four self terms and six directed cross terms.
  It uses symmetric contrastive alignment and three balanced reference-relative
  native difference terms. The bus is independently applied per owner,
  synchronized through the shared trunk gradients, fitted on calibration
  anchors, and frozen across Stage B.
- Stage B uses the invertible mean-and-contrasts input, feature-axis z-score,
  ReLU and pool-wide partition-specific top-k. Activation/AuxK gradients reach
  the readout and activation decoders. Detached binary support keeps both
  physical losses confined to the rank-one factors. The Adam group definitions
  and unit write-vector update sequence are unchanged.
- The Delta target and each rank-one operator difference act on the same
  reference physical input. The target derivative is scaled by the frozen
  energy and the equal pair/bank weights. The reference receives the negative
  sum once. Ordinary reference reconstruction has a single owner weight.
  Gradient calibration uses the pre-projection factors on identical fixed
  anchors. The CPU suite compares these paths with independent dense
  constructions and finite differences.
- The corpus, checkpoint protocol, stage transitions, exact cursor and Adam
  restoration, joined metric lineage, validation binding and Workbench
  serialization were checked through the runtime code and CPU fixtures.
  Behavioral fixtures require exact label/response and adjudication coverage.
  Localization checks canonical same-direction contrasts and an independent
  confirmation set. These checks do not establish semantic independence.

[Mathematics](MATHEMATICAL_FORMULATION.md) · [Math-to-code traceability](MATH_TO_CODE.md)
· [Checkpoint details](CHECKPOINT_AND_RESUME.md) · [Behavioral limits](BEHAVIORAL_QUALIFICATION.md)

## CPU verification

The starting tree passed 159 tests from a fresh Git export on Linux, with no
failures or skips. The handoff suite covers the original numerical and
four-owner Gloo integration paths plus the regressions above. The following
command runs the full applicable suite from the checkout root.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 GLOO_SOCKET_IFNAME=lo \
  python -m pytest -q -ra \
    tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py \
    tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py \
    tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py \
    tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py \
    tests/test_llama_em_screen.py \
    tests/test_experiment_f_{readiness,remediation,behavior_final,production_gate,qualification_storage}.py
```

A clean export of `a7c91f08527f20808cbd872ee4b92ff5a98a8adc` passed **164 tests**
with zero failures, zero skips and 15 library or fixture warnings in 129.40
seconds. Linux x86-64, Python 3.13.15, PyTorch 2.8.0, Transformers 4.57.6,
PEFT 0.18.1, safetensors 0.8.0, NumPy 2.5.3 and pytest 9.1.1 were used with
CUDA hidden. The prepared pinned environment was reused.

| Numerical check | Observed maximum |
|---|---:|
| FP64 rank-one forward absolute difference | 5.551e-17 |
| FP64 central finite-difference absolute error | 1.243e-11 |
| BF16 synthetic reconstruction absolute difference | 3.983e-3 |
| Four-owner FP32 absolute difference | 4.883e-4 |
| Four-owner FP32 relative difference with 1e-5 denominator floor | 1.490e-3 |

A fresh local clone at `a7163c421c5aaffe879f8f5575890066c3973cb7` ran the
quickstart with five updates, 60 anchors, two fixed validation events, four
owner checkpoint receipts and a complete model-only snapshot. The dry plan
generated 18 commands and the default checkpoint estimate returned
720,532,996,128 bytes including reserve. The subsequent changes are confined
to the test fixture and documentation. Ruff and shell syntax passed for the
handoff implementation. The 212 relative documentation targets checked
before appending this receipt resolved locally.

The mentor still needs the real five-domain corpus and its approval, the
behavioral and layer-window decisions appropriate to the chosen protocol,
the two GPU qualification runs, and measured storage and phase budgets.
The canceled historical four-GPU queue entry supplies no GPU verification.
No GPU workload or Slurm action was performed for this handoff.
