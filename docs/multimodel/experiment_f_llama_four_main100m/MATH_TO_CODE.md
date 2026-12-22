# Implementation traceability

The [mentor mapping](../../llama_four_aspd/MATH_TO_CODE.md) covers the scientific kernels and the independent dense and FP64 comparisons. The following entries trace Experiment F's runtime changes.

| Quantity | Implementation | Verification |
|---|---|---|
| Native (x,y,H_{mathrm{PRE}},H_{mathrm{MID}}) | [native.py](../../../aspd/multimodel/llama_four/native.py), `load_native`, registry and native hook capture | Tiny real PEFT load, frozen checkpoint, Gloo |
| `L_self, L_cross, L_NCE, L_preserve` | [llama_four.py](../../../aspd/multimodel/v3/llama_four.py), `warmup_bank` | Independent four-owner loss/gradient comparison |
| Invertible mean/contrast joint latent | `joint_latent` and [trainer.py](../../../aspd/multimodel/llama_four/trainer.py) `joint_inverse` | Exact synthetic round trip within floating tolerance |
| Shared/Delta positive slots and age | `select`, `Owner.codes`, [firing.py](../../../aspd/multimodel/llama_four/firing.py) | Tie, zero, per-pool/global entropy and frozen validation fixtures |
| Common-input Delta and reference derivative | `Owner.delta_term`, `reference_star_delta`, `energy_weights` | Independent four-owner autograd and FP64 finite differences |
| Sparse global and validation metrics | [metrics.py](../../../aspd/multimodel/llama_four/metrics.py), `aggregate`, `owner_metrics` | Resume-aware journal, joint exposure and support digests |
| Exact numerical readiness | [preflight.py](../../../aspd/multimodel/llama_four/preflight.py), `verify_native_receipt`, `validate_trajectory` | 168 real local adapter matrix fixtures and intentionally incomplete receipts |
| Production authorization | [review.py](../../../aspd/multimodel/llama_four/review.py), `review_contract` | Absent review fails closed. Real researcher evidence remains pending. |

## Hardened verification mapping

| Invariant | Code and independent verification |
|---|---|
| Same-input physical Delta and signed derivative | [Reference-star action and autograd](../../../aspd/multimodel/v3/llama_four.py) and [sparse trainer](../../../aspd/multimodel/llama_four/trainer.py). Independent FP64 matrices and four-owner Gloo gradient checks. |
| Frozen bus and exact resume | [Stage runner](../../../aspd/multimodel/llama_four/run.py) and [recovery](../../../aspd/multimodel/llama_four/recovery.py). CPU checks cover equivalent uninterrupted and resumed model/Adam state and stale Stage A calibration. |
| Macro FVU, energy-weighted action, global firing | [Metrics](../../../aspd/multimodel/llama_four/metrics.py) takes ratios after summing residuals and energies. [Firing](../../../aspd/multimodel/llama_four/firing.py) forms entropy after summing component counts. |
| Behavioral coverage and common-window qualification | [Behavior](../../../aspd/multimodel/llama_four/behavior.py), [localization](../../../aspd/multimodel/llama_four/localization.py) and [review](../../../aspd/multimodel/llama_four/review.py). Negative CPU cases cover partial, changed or incompatible evidence. |
| Active AuxK and measured memory | [Probe](../../../aspd/multimodel/llama_four/auxk_probe.py) calls the existing loss. [GPU evidence](../../../aspd/multimodel/llama_four/gpu_evidence.py) requires observed owner, phases and overall maxima. CPU fixtures cover eligibility, gradients and peak reset. |
| Fixed-support contrasts | [Replay](../../../aspd/multimodel/llama_four/replay.py) applies the physical action to live native matrix input at the prefix position. A two-projection independent CPU fixture checks order, output and sham identity. |

| Audited expression | Source location in the CPU-tested implementation |
|---|---|
| Mean-and-contrast joint representation | [Llama core, joint_latent](../../../aspd/multimodel/v3/llama_four.py#L83) |
| Stage A self, cross, InfoNCE and preserve | [Llama core, warmup_bank](../../../aspd/multimodel/v3/llama_four.py#L142) |
| Native weight difference on identical input | [Llama core, frozen_parameter_action](../../../aspd/multimodel/v3/llama_four.py#L207) |
| Signed gradient aggregation | [Llama core, reference_star_delta](../../../aspd/multimodel/v3/llama_four.py#L232) |
| Positive BatchTopK and balanced resolved-matrix weights | [Trainer, select](../../../aspd/multimodel/llama_four/trainer.py#L48), [energy_weights](../../../aspd/multimodel/llama_four/trainer.py#L68) |
| Calibration and complete sparse loss | [Trainer, calibrate](../../../aspd/multimodel/llama_four/trainer.py#L532), [sparse_pool](../../../aspd/multimodel/llama_four/trainer.py#L606) |
| Shared reduction, tangent projection and Adam | [Trainer, finish_update](../../../aspd/multimodel/llama_four/trainer.py#L753) |
| Recovery-bound calibration and immutable milestone index | [Runner, verify_calibration](../../../aspd/multimodel/llama_four/run.py#L291), [complete_milestone](../../../aspd/multimodel/llama_four/run.py#L302) |
