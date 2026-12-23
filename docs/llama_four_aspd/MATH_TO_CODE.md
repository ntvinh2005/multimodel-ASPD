# Mathematical traceability

Shapes omit the singleton pool batch axis used by the implementation. (A) is accepted anchors per selection pool, (C) is features per bank, and (D=3072) is latent width.

| Quantity | Definition | Shape | Source and location | Check | Status |
|---|---|---|---|---|---|
| Canonical anchor a | Parent split, prefix intersection and quota-ordered cursor | A IDs and four token maps | [data.py](../../aspd/multimodel/llama_four/data.py), `build_store`, `Reader.pool` | Cursor replay with pending document; exact aligner regression | CPU, tokenizer scale pending |
| H, x, y | Bank residual snapshots and projection pre/post hooks | [A,8,4096], [A,d_in], [A,d_out] | [trainer.py](../../aspd/multimodel/llama_four/trainer.py), `Owner.capture`; [training_capture.py](../../aspd/multimodel/v3/training_capture.py), `capture_family_pool` | Tiny Llama capture to sparse update | CPU |
| Normalized H, z, Q and native reconstruction | Fixed normalization, adapters, shared residual trunks and inverse normalization | [A,8,4096], [A,D], [A,8,4096], [A,8,4096] | [uab_aspd.py](../../aspd/multimodel/v3/uab_aspd.py), `OwnedBus`; [trainer.py](../../aspd/multimodel/llama_four/trainer.py), `Owner.fit` | Independent dense-stage loss, gradient and Adam parity | CPU |
| Self, cross, NCE and difference losses | Equal-owner, directed-edge, and target-bank reductions | Scalars | [llama_four.py](../../aspd/multimodel/v3/llama_four.py#L119), `warmup_bank` | Single-process dense-stage objective and every gradient | CPU |
| Mean, contrasts and joint latent | Mean and three reference contrasts | [A,D] and [A,4D] | [llama_four.py](../../aspd/multimodel/v3/llama_four.py#L83), `joint_latent`; [trainer.py](../../aspd/multimodel/llama_four/trainer.py), `joint_inverse` | FP64 round trip | CPU |
| Continuous gate and detached support | Full-bank z-score, ReLU, one BatchTopK, detached physical support | [A,C] and sparse coordinates | [encoder.py](../../aspd/multimodel/v3/encoder.py#L251), `FeatureReadout`; [trainer.py](../../aspd/multimodel/llama_four/trainer.py), `unified_batch_topk`, `Owner.codes` | Positive-support isolation, ties, all-zero, rank parity, activation gradient | CPU |
| Activation target, prediction and FVU | L2 target, physical activation decoder, centered FVU | [A,4096] and scalar | [activation_targets.py](../../aspd/multimodel/v3/activation_targets.py), `prepare_activation_target`; [objective.py](../../aspd/multimodel/v3/objective.py#L148), `full_activation_fvu`; `Owner.sparse_pool` | Dense activation baseline, every readout/decoder gradient | CPU |
| AuxK loss | Bias-free recovery of detached residual, aggregate dead budget | Scalar and sparse coordinates | [objective.py](../../aspd/multimodel/v3/objective.py#L210), `auxk_dead_feature_loss`; `Owner.sparse_pool` | Historical Delta/AuxK regression; Stage B tiny run | CPU |
| Rank-one operator, output and internal FVU | Rank-one products with detached support; native-space FVU | [C,d_out,d_in] implied, [A,d_out] and scalar | [reconstruction.py](../../aspd/multimodel/v3/reconstruction.py#L288), `RankOneMatrixBank`; `Owner.plain_loss` | Explicit dense operator, FP64 derivative and BF16 sanity, every factor gradient | CPU |
| Native and predicted Delta | Target minus reference on the same reference physical input, evaluated across the whole dictionary | [A,d_out] | [trainer.py](../../aspd/multimodel/llama_four/trainer.py), Owner.full_dictionary_delta | Four-owner dense oracle and evaluation immutability |
| Held-out Delta NSE and cosine | Per-matrix pooled sufficient statistics, macro and weighted resolved-matrix reductions | Scalar per group | [metrics.py](../../aspd/multimodel/llama_four/metrics.py), owner_metrics | Undefined-energy and grouped-reduction regression |
| Sparse total loss and optimizer state | Activation and Internal FVU plus weighted AuxK, shared SUM, unit-write constraint, exact Adam | Scalar and owner tensor/state trees | [trainer.py](../../aspd/multimodel/llama_four/trainer.py), `Owner.sparse_pool`, `finish_update`; [recovery.py](../../aspd/multimodel/llama_four/recovery.py) | Single-process loss/gradients, matched optimizer moments and exact replay | CPU, NCCL pending |

The independent release oracle is in [test_llama_four_aspd_release.py](../../tests/test_llama_four_aspd_release.py). The earlier reference-star tests remain in [test_multimodel_llama_four_em.py](../../tests/test_multimodel_llama_four_em.py).


## Cross-checks outside the objective

| Concern | Production path | Evidence |
|---|---|---|
| Frozen native coordinate inventory | `native.source_layouts`, `load_native`, `validate_native`; source manifest pins one reference snapshot and three rsLoRA revisions with file checksums | CPU registry and local PEFT fixtures. Full 8B runtime pending. |
| Physical gradient reduction | `Owner.finish_update` sums shared parameter gradients. Model-specific physical factors receive owner-local Internal FVU gradients. The historical baseline retains the signed reference-star reduction. | Independent four-owner dense gradient comparison. |
| Optimizer and checkpoint | `Owner.finish_update` projects the write gradient before Adam and renormalizes afterward. `optimizer_and_scheduler` initializes exact zero Adam counters before the first sparse update. `Recovery` verifies bytes, lineage and owner state. | Continuous and interrupted trajectories compare model, optimizer, scheduler and cursor. |
| Read-only diagnostics | Unified `heldout` uses the full-dictionary Delta helper under no-grad. Legacy gradient probes live only in the partitioned path. `firing.aggregate_firings` reduces detached counts. | Next-update gradients and parameters match with and without the probe. Fixed held-out evaluation preserves serialized training state. |
| Merge diagnostic estimand | `verification.merge_matrix_diagnostic` independently reconstructs LoRA and the PEFT rounding order and scores the action on common reference inputs when available. | Tiny PEFT fixtures for all projections and three targets. Full real model measurement pending. |
