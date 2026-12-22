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
