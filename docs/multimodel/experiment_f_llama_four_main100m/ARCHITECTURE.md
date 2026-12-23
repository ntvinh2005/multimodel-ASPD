# Native geometry and two-stage interface

The Llama registry uses 32 layers, width 4,096, MLP width 14,336, 32 query heads and 8 KV heads of width 128. Four query heads share each KV head. Native RoPE and causal masking are untouched. The configured 8-layer window has 56 matrices per owner and 224 in all. PRE uses the residual at the input to `input_layernorm` and gates Q/K/V. MID uses the input to `post_attention_layernorm` and gates O and the three MLP projections. O's physical input is the head-output concatenation. The MID selector observes O's downstream residual and every bank can observe later selected layers at the same anchor. Those are offline explanatory coordinates. An online reading would require a separately validated causal selector. Training runs each document with the native causal mask and does not present future token states to the anchor.

| Matrix | Native out × in |
|---|---:|
| Q, O | 4096 × 4096 |
| K, V | 1024 × 4096 |
| Gate, Up | 14336 × 4096 |
| Down | 4096 × 14336 |

```mermaid
flowchart LR
  H["Each owner's eight residuals per bank"] --> A["Fixed per-site scaling and private 4096→384 adapters"]
  A --> E["Shared encoder applied independently"]
  E --> Z["Four 3072-wide latents"]
  Z --> D["Stage A shared decoder and recipient adapters"]
  Z --> J["Stage B mean and three contrasts"]
  J --> G["Z-score, ReLU, single pooled BatchTopK per bank"]
  G --> AD["Continuous activation decoding"]
  G --> PD["Detached binary physical reconstruction"]
```

See [mentor architecture](../../llama_four_aspd/ARCHITECTURE.md) for exact block definitions, initialization and the relation to UAB.

## Source identity audit

The [immutable source manifest](../../../configs/multimodel/llama_four_em_screen.json) supplies the exact backbone and target revisions and file hashes. CPU inspection verified every available metadata and adapter file, plus four compatible fast tokenizer inventories, each with 128,256 IDs. BOS is 128000, tokenizer EOS is 128009, padding is 128004, and native generation stops on 128001, 128008 and 128009. Two shared chat-template token probes, including Unicode and a multi-turn prefix, passed. The reference's missing local base shards were previously streamed and hash-verified by the archival screen. Current real-model inference remains unexecuted.

Each adapter has 448 tensors over all 32 layers, rank 32 and alpha 64, with rsLoRA scale (64/\sqrt{32}\). A and B have native `[32,d_in]` and `[d_out,32]` coordinates. Safe merge casts the PEFT update into the base dtype before adding. The independent matrix test requires exact agreement with that rounding order and reports the effective BF16 action relative to FP32 LoRA. Separate adapter directories and newly loaded frozen bases prevent cross-target contamination. The adapter manifests have a null historical base revision.
