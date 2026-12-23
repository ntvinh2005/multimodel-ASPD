# Testing

From the checkout root with the pinned environment active, run

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 ASPD_RUN_GLOO=1 GLOO_SOCKET_IFNAME=lo \
  python -m pytest -q -s tests/test_llama_four_release_audit.py tests/test_llama_four_production_cpu.py \
  tests/test_llama_four_review_fixes.py tests/test_llama_four_aspd_release.py \
  tests/test_multimodel_llama_four_em.py tests/test_multimodel_delta_aspd.py \
  tests/test_multimodel_gemma4_uab.py tests/test_multimodel_v3_main500m_alignment_audit.py
ruff check aspd/multimodel/llama_four aspd/multimodel/v3/llama_four.py tests/test_llama_four_aspd_release.py
ruff format --check aspd/multimodel/llama_four tests/test_llama_four_aspd_release.py
git diff --check
bash -n scripts/llama_four_aspd/launch.sh scripts/llama_four_aspd/gpu_preflight.sh scripts/llama_four_aspd/generic.sbatch scripts/llama_four_aspd/hipergator.sbatch
```

An opt-in test starts four local Gloo owners, constructs tiny independent frozen Llamas, captures native activations and projections, and compares the distributed dense and sparse objectives to explicit single-process calculations. The tests distinguish slot allocation from actual positive support and check the detached physical route. The stage boundary test compares reference gradients, verifies the frozen bus, restores shards and Adam moments, and performs the identical next update and data-cursor advance. The synthetic CPU commands run no externally released checkpoints. Report the errors from the observed test environment together with the acceptance rule, `rtol=6e-5, atol=6e-6`, for FP32 distributed comparisons. A tiny maximum relative error can exceed the comparison's relative term near zero when its absolute error is small. See the [mentor branch test report](../multimodel/experiment_f_llama_four_main100m/TEST_REPORT.md) for current results.

## Mentor GPU verification

Preallocate four GPUs with adequate memory and prepare a real-corpus subset using the reduced smoke configuration. Run the [NCCL preflight](../../scripts/llama_four_aspd/gpu_preflight.sh) only inside the mentor's allocation.

```bash
scripts/llama_four_aspd/gpu_preflight.sh "$MODEL_ROOT" "$REDUCED_CORPUS" "$NEW_PREFLIGHT_DIR" --storage-root "$PROJECT_STORAGE" --execute
```

On Lustre add the verified `--lustre-project-id`. The combined storage check runs before real-model verification. This compares uninterrupted with checkpoint-split native trajectories and fixed held-out receipts. It also records source merge parity and training reconstruction. Compare allocated and reserved memory, staging time and admitted disk capacity separately at the full dictionary and selection-pool size before production. GPU preflight, external model qualification, real corpus certification, native localization, and actual checkpoint evaluation were not executed as part of the release.

The four-owner CPU integration test runs the production entry points across four unequal/equal stage ceilings. It also stops after Stage A, transitions directly to zero-update Stage B for unified training and exercises the separate historical calibration only in the partitioned fixture, repairs a simulated torn append, resumes after a sparse update, and evaluates recovery and model-only checkpoints. It compares both terminal DCP trees bitwise and compares the active trajectory, pool and support digests. The independent loss test verifies exact next-update gradients with the diagnostics enabled or disabled.
