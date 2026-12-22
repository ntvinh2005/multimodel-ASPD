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
  J --> G["Z-score, ReLU, partitioned BatchTopK"]
  G --> AD["Continuous activation decoding"]
  G --> PD["Detached binary physical reconstruction"]
```

See [mentor architecture](../../llama_four_aspd/ARCHITECTURE.md) for exact block definitions, initialization and the relation to UAB.
