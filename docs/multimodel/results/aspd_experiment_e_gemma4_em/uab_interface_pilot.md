# Gemma 4 pilot with a shared encoder and decoder interface

Job 55979265 trained a joint ASPD encoder using auxiliary reconstruction heads. Its staged arm finished at effective dictionary sizes of 362 PRE and 466 MID. The centered arm reached 872 PRE and 823 MID at the same exposure count. This pilot tests a model-wise interface with separately produced latents, a shared encoder and decoder, and both cross-decoding directions. The centered and staged comparators reuse the four measured validation pools from job 55979265.

## Architecture and formulation

[UAB Section 3](https://arxiv.org/html/2608.09521v1#S3) defines $E_n=\Phi^{\mathrm{in}}\circ A_n^{\mathrm{enc}}\circ N_n$ and $D_n=N_n^{-1}\circ A_n^{\mathrm{dec}}\circ\Phi^{\mathrm{out}}$. Neither map requires another model's activation. The [reference implementation](https://github.com/suhyeon0123/UAB) uses width-preserving, two-block residual MLP trunks at bus width 3,072. Each block applies LayerNorm and two affine maps with GELU on the residual branch. This pilot implements that topology separately for PRE and MID.

Both models' ordered L16–L23 activations have shape $8\times2560$ per bank and anchor. Model-specific feature means and standard deviations are fit once on the first 2,048-anchor training pool and frozen. A feature standard deviation is floored at $10^{-3}$ times its layer's RMS standard deviation, with an absolute floor of $10^{-8}$. This diagonal normalization avoids estimating or materializing a $20{,}480\times20{,}480$ whitening matrix from the small calibration pool. For each layer the independent model adapters use a 2,560-to-384 encoder and a 384-to-2,560 decoder. They form block-diagonal linear maps apart from their biases. The eight named slices are concatenated into a 3,072-wide state. The shared residual MLPs can mix slices. The decoder adapter returns each ordered slice to its physical layer. This keeps layer identity at each model boundary, uses the paper's bus width, and gives each layer a 6.67-fold compression.

Stage A uses self and ordered cross mean squared errors in the recipient's normalized coordinates. Let $q_{n\leftarrow m}=A_n^{\mathrm{dec}}\Phi^{\mathrm{out}} z_m$, $z_m=E_m(h_m)$, and $\widehat h_n=N_n^{-1}q_{n\leftarrow n}$. For each bank and pool the minimized loss is

$$
L_A=\tfrac12\sum_n \operatorname{MSE}(q_{n\leftarrow n},N_n h_n)
+\tfrac12\sum_{m\ne n}\operatorname{MSE}(q_{n\leftarrow m},N_nh_n)
+0.1\,L_{\mathrm{InfoNCE}}+0.1\,L_{\mathrm{diff}}.
$$

The symmetric InfoNCE loss uses cosine logits divided by 0.07 and all other matched anchors in the same 2,048-anchor pool as negatives. $L_{\mathrm{diff}}$ is the mean over layers of $\operatorname{MSE}((\widehat h_T-\widehat h_R)-(h_T-h_R))$ divided by the native difference energy on matched anchors. The denominator is floored at $10^{-6}$ of the mean two-owner native energy, with an FP32 tiny guard. This term protects the difference between independently reconstructed native states. Each bank and each pool receives equal weight. Adam uses $3\times10^{-4}$ for private adapters and $10^{-4}$ for shared trunks. The backbone, sparse readout, activation decoders and physical factors are frozen during these 128 updates.

Before Stage B, the interface is evaluated with the original two exact calibration pools, without optimizer updates. The gate requires raw self-FVU below 1 for each layer, mean normalized cross-FVU below 1 in both directions, and native difference reconstruction better than a zero-difference prediction with positive cosine for both banks. The final held-out comparison uses a separate frozen validation population. A failed transition preserves the dense interface and measured errors.

Stage B freezes all bus parameters and normalization buffers. It concatenates $[(z_R+z_T)/2,\ z_T-z_R]$ for the $6{,}144\to8{,}192$ common gate readout. This pair map is invertible before the readout. It gives the readout access to the signed latent difference and creates a single shared support. Feature z-score, ReLU, the 6,144/2,048 Shared/Delta partition, Dual-K 24/8, AuxK, activation reconstruction and physical factor objectives are inherited exactly. The original optimizer gets 385 sparse updates. The pilot is capped at 513 total updates, 4,202,496 accepted anchors.

## Gradient audit and interpretation

Activation FVU and AuxK can update the sparse readout and activation decoders. Both physical matrix FVU and common-input parameter delta use detached binary support. They train the physical factors without teaching the readout which discrete features should carry the parameter difference. The paired readout input and Stage A difference term retain information available for selection. Their effects do not change that gradient route. Synthetic distributed tests compare the complete Stage A gradients with a single-process reference and test frozen Stage B latents and detached readout gradients. Real runs compare frozen model state before and after training.

The comparison at equal total exposure uses centered step 513. The comparison at equal sparse updates uses centered step 385. The previous auxiliary-head staged arm matches both counts at its final step. All arms retain the same corpus order and evaluate the same validation anchors. The centered 385-step control trains on an earlier segment than the sparse portion of either staged arm. The architectural and schedule differences define a bundled comparison.

## Resource and checkpoint design

The launch uses two B200s, one native model owner per device. Analytical counts and the exact model-only payload estimate are derived from the executed registry in admission. The terminal checkpoint enables evaluation replay, including the frozen interface, sparse readout, activation decoders and rank-one factors. It does not carry sparse optimizer state. The terminal evaluation reloads the checkpoint and emits activation and internal FVU, parameter delta, logits, latent rank, bank health, partition utilization and matched comparisons. Time, peak memory and storage are recorded separately. This document describes the preregistered run and does not imply its scientific result.
