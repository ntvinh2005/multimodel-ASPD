# Architecture

One frozen Llama-3.1-8B model lives on each owner. The reference and three targets share the physical Llama coordinate inventory. Llama has 32 decoder layers, hidden width 4,096, FF width 14,336, 32 query heads and eight key/value heads of width 128. Native RoPE, causal masking, four-query GQA groups and the two residual additions remain in the published Transformers forward.

| Bank | Grounding residual hook | Physical projections | Weight shape (out × in) |
|---|---|---|---|
| PRE | Input to `input_layernorm` | Q | 4,096 × 4,096 |
| PRE | Same | K, V | 1,024 × 4,096 each |
| MID | Input to `post_attention_layernorm`, after adding attention residual | O | 4,096 × 4,096 |
| MID | Same | Gate, Up | 14,336 × 4,096 each |
| MID | Same | Down | 4,096 × 14,336 |

O uses the physical concatenated attention-head output as its input and belongs to MID under the inherited registry. All projections have independent forward input/output hooks. The eight-layer window gives 56 physical targets per owner, 224 in total. Factor arrays U and V have shapes `[C,d_out]` and `[C,d_in]`. The native forward can end after the last selected layer when recording training captures. Native logits require a complete forward.

## Dense interface

Per model, site and selected layer, a fixed per-channel standardized residual feeds a private `4096 → 384` affine map. Broader layer-wise inputs retain explicit layer-slot identity. Concatenation gives a 3,072-dimensional vector. The shared encoder takes each model's vector independently. The shared decoder trunk takes either the same model’s latent for self-reconstruction or a partner’s latent for cross-reconstruction. It returns a vector split into eight layer slices. Eight recipient-specific `384 → 4096` affine maps and recipient-specific denormalization recover native coordinates.

The encoder and decoder trunks are distinct for PRE and MID. Each trunk has two residual blocks with LayerNorm, a same-width biased affine, GELU, and a second same-width biased affine, in that order. The skip path starts after projection. PyTorch default initialization applies to the shared trunks and readouts. Layer affine maps draw weights and biases uniformly within the inverse square root of input width. The shared initial weights come from rank zero. Owner-private initialization uses stable rank-offset seeds.

The shared/private interface and self/cross reconstruction are inspired by UAB. The explicit eight-layer packing, per-site calibration, paired-anchor contrastive recipe, difference preservation and downstream common-input physical decomposition follow the ASPD research design. [UAB](https://arxiv.org/abs/2608.09521)

## Sparse stage

The common gate is conditioned on the four bus coordinates. A per-bank 12,288 → 8,192 affine readout follows the mean-and-contrasts transform. Its sole latent slot makes the existing mean readout an identity over that slot. The shared gate keeps feature indices comparable across owners and conditions the reconstructed operators on common context. Same-index physical components can still have different functions.

Two banks preserve separate sparsity competitions for attention-grounded and later residual-grounded features. The Shared and Delta subsets reserve capacity for a common backbone and differences. Both reconstruct all native models, while only the Delta subset receives the explicit difference objective. Partition membership is fixed from the first sparse update, using the final quarter of feature IDs for Delta from fresh initialization. This is separate from the historical frequency-stratified partition for continuation from trained features.
