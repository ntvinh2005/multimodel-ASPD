# Mathematical formulation

Let $n\in\{R,M,F,S\}$ index the models, $p\in\{\mathrm{PRE},\mathrm{MID}\}$ index their banks, $a$ index canonical anchors in pool $\mathcal B$, and $j$ index a logical matrix. Each matrix uses its own physical input $x_{n,j,a}$. Independently captured residual rows $H_{n,p,a}\in\mathbb R^{8\times4096}$ ground the gates.

## Stage A

Fixed channel-wise calibration uses $\bar H=(H-\mu)/s$ with $s=\max(\sqrt v,10^{-3}\sqrt{\operatorname{mean}_{c}v},10^{-8})$ per layer. The variance $v$ is the population variance. Per-model, per-bank affine layer adapters $A$ and $B$, shared two-block trunks $\Phi_{\rm in}$ and $\Phi_{\rm out}$, and the recipient's normalization give

$$
z_{n,p,a}=\Phi_{\rm in,p}(\operatorname{concat}_{\ell} A_{n,p,\ell}\bar H_{n,p,a,\ell}),
\quad Q_{n\leftarrow m}=B_{n,p}\operatorname{split}_{8}(\Phi_{\rm out,p}(z_{m,p,a})),
\quad \tilde H_{n\leftarrow m}=\mu_n+s_n\odot Q_{n\leftarrow m}.
$$

Let $E=\{(R,m),(m,R):m\ne R\}$ with the recipient listed first. Evaluate each term independently in each bank, then average over both banks.

$$
L_{\rm self}=\tfrac14\sum_n\operatorname{MSE}_{a,\ell,c}(Q_{n\leftarrow n},\bar H_n),\qquad
L_{\rm cross}=\tfrac16\sum_{(n,m)\in E}\operatorname{MSE}_{a,\ell,c}(Q_{n\leftarrow m},\bar H_n).
$$

$$
L_{\rm NCE}=\tfrac16\sum_{(n,m)\in E}\operatorname{mean}_{a}
\left[-\log\tfrac{\exp(\langle \operatorname{unit}(z_{n,a}),\operatorname{unit}(z_{m,a})\rangle/\tau)}
{\sum_{a'\in\mathcal B}\exp(\langle \operatorname{unit}(z_{n,a}),\operatorname{unit}(z_{m,a'})\rangle/\tau)}\right].
$$

The temperature is $\tau=0.07$ and latent normalization uses a $10^{-12}$ norm floor. Each matched anchor is its diagonal positive. Other rows in its pool, including rows from the same document, are negatives. Let $d^H_m=H_m-H_R$ and $\hat d^H_m=\tilde H_{m\leftarrow m}-\tilde H_{R\leftarrow R}$.

$$
L_{\rm preserve}=\tfrac13\sum_{m\ne R}\operatorname{mean}_{\ell}
\frac{\operatorname{mean}_{a,c}(\hat d^H_m-d^H_m)^2}
{\max(\operatorname{mean}_{a,c}(d^H_m)^2,\,
10^{-6}\operatorname{mean}_{a,c}((H_m^2+H_R^2)/2),\,\mathrm{tiny}_{32})}.
$$

$$
L_A=\operatorname{mean}_{p}(L_{\rm self}+L_{\rm cross}+0.1L_{\rm NCE}+0.1L_{\rm preserve}).
$$

## Stage B

The dense interface and the fitted normalization buffers are frozen. Let $z_\mu=(z_R+z_M+z_F+z_S)/4$ and $\delta_m=z_m-z_R$. The joint input is $[z_\mu;\delta_M;\delta_F;\delta_S]$. Before the sparse projection, the inverse is $z_R=z_\mu-(\delta_M+\delta_F+\delta_S)/4$, $z_m=z_R+\delta_m$.

Each bank applies affine projection $b=W_p z_{\rm joint}+c_p$ and $s=\mathrm{ReLU}((b-\operatorname{mean}_i b)/\sqrt{\operatorname{var}_i b+10^{-5}})$. The variance uses all features of the anchor, with population correction. For $A$ valid anchors, one BatchTopK ranks the complete $[A,C]$ score tensor and allocates $KA$ slots at $C=8192$, $K=32$. Ties prefer the earlier flattened anchor then lower feature ID. Only positive scores in those slots form $g^s$ and $g^b=\operatorname{stopgrad}(\mathbf1[g^s>0])$. The pool average positive support is at most 32. Individual anchors can have different support counts.

$$
P_{n,j,i}=u_{n,j,i}v_{n,j,i}^{\top},\quad
\hat y_{n,j,a}=\sum_i g^b_{p(j),a,i}\,u_{n,j,i}(v_{n,j,i}^\top x_{n,j,a}),\quad
y_{n,j,a}=W_{n,j}x_{n,j,a}.
$$

$$
t_{n,p,\ell,a}=H_{n,p,a,\ell}/\max(\|H_{n,p,a,\ell}\|_2,10^{-6}),\quad
\hat t_{n,p,\ell,a}=D_{n,p,\ell}g^s_{p,a}+b_{n,p,\ell}.
$$

For a pool target $T[A,d]$, $\mathrm{FVU}(\hat T,T)=\sum_{a,c}(\hat T-T)^2/\sum_{a,c}(T_{a,c}-\operatorname{mean}_{a'}T_{a',c})^2$. The denominator must exceed $10^{-8}$ in summed FP32 units. Activation FVU uses the L2-normalized residual. Internal FVU uses the native physical matrix output. Both average models and banks equally, then average layers for activation or matrices within bank for internal. Each update averages its equal-sized pools.

AuxK selects up to 2,048 highest post-ReLU scores **per anchor** from the features absent for 320 consecutive pools. Its bias-free auxiliary decoder targets $t-\operatorname{stopgrad}(\hat t)$ and divides squared error by the original activation target’s centered variance. All dictionary indices are eligible for the auxiliary budget. Zero scores have zero write and zero direct auxiliary gradient. An empty auxiliary prediction contributes zero.

$$
L_B=L_{\rm activation}+L_{\rm internal}+0.03125\,L_{\rm AuxK}.
$$

Stage B initializes directly from the verified terminal Stage A checkpoint.
The joint projection, continuous amplitudes and activation decoders use FP32.
Physical computations use detached support and the existing BF16 indexed
CUDA forward with FP32 loss. Tangent projection is applied to write gradients
before Adam, then write vectors are restored to unit norm. Each update uses
four equally weighted pools. Owner-local losses already carry their global
weights, so shared gradients use SUM across owners. Local physical gradients
come from the owner's native internal reconstruction. Adam uses betas
(0.9, 0.99), epsilon 1e-8, zero decay and constant learning rates.

| Term | Gradient recipients | Fixed inputs |
|---|---|---|
| Dense self | Owner adapters, shared encoder and decoder | Native activations and calibration statistics |
| Dense cross | Donor input adapter and shared encoder, recipient output adapter and shared decoder | Recipient normalized target |
| Dense contrastive | Both input adapters and shared encoder | Aligned anchor correspondence |
| Dense difference | Reference and target adapters and shared trunks | Native difference and scale |
| Sparse activation | Shared readout and owner activation decoder | Frozen bus and normalized native targets |
| AuxK | Shared readout and owner activation decoder | Detached residual and dead-feature membership |
| Internal | Owner rank-one factors | Binary support, native inputs and outputs |

### Fixed held-out parameter Delta

$$
d_{m,j,a}=(W_{m,j}-W_{R,j})x_{R,j,a},\qquad
\hat d_{m,j,a}=\sum_{i=1}^{C}g^b_{p(j),a,i}(P_{m,j,i}-P_{R,j,i})x_{R,j,a}.
$$

The reference broadcasts the physical input and its reconstructed action.
It broadcasts its effective BF16 weight in output-row blocks, so the target
subtracts BF16 weights in FP32 before acting on the identical input. The
diagnostic runs under `no_grad` across the complete fixed validation set.
Report `full_dictionary_delta_nse` as $\sum_a\|\hat d-d\|^2/\sum_a\|d\|^2$
and cosine as $\sum_a\langle d,\hat d\rangle/(\sqrt{\sum_a\|d\|^2}
\sqrt{\sum_a\|\hat d\|^2})$. Sum the sufficient statistics before taking
the ratios. A matrix with total native energy at or below $10^{-12}$
has null NSE and cosine. Cosine is also null for insufficient predicted
energy. Bank, layer and target summaries report an unweighted mean of
resolved matrix NSEs and the energy-weighted ratio over the same resolved
matrices. Held-out statistics have no optimizer dependency.

The prior partitioned objective is available in the
[legacy configs](../../configs/llama_four_aspd/legacy_partitioned) and
[historical mathematical formulation](https://github.com/ntvinh2005/multimodel-ASPD/blob/cb8b68c984755db66ec64e11638ace680b8a7eaa/docs/llama_four_aspd/MATHEMATICAL_FORMULATION.md).

## Observational dictionary metrics

For the complete bank $I$ and a measured anchor population $B$, sum positive support by feature first, $f_i=\sum_{a\in B}\mathbf1[g^s_{a,i}>0]$. Set $p_i=f_i/\sum_{j\in I}f_j$ and report $\exp(-\sum_i p_i\log p_i)$, the mass of the largest 1%, 5% and 10% of counts, and the fraction of features with $f_i>0$. Empty support reports zero concentration and effective size. Mean per-pool effective size is a separate statistic. Selected slots aggregate the nominal pool budgets $|B|K$. Actual positive support is $\sum_i f_i$, and mean active components per anchor divides it by $|B|$. Training dead status is based on consecutive absent training pools, including when read for validation. It is independent of the firing population. Fixed validation uses every pool. Sampled training windows expose their coverage. Reporting reads detached support and does not change any objective or update.
