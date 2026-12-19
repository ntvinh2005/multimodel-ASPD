# Gemma 4 shared encoder and decoder pilot results

**DIVERSITY_RECONSTRUCTION_TRADEOFF.** Job 56001503 completed all 513 updates and held-out evaluation. The independently encoded UAB-style interface sustained broad firing across both banks and both partitions. Native-logit replay also improved on the common held-out pool. Activation FVU in MID marginally exceeded the original qualification threshold, and fidelity of the learned Delta partition declined in both banks.

## Execution and audit

Execution commit was `c2c8c1ac375b594b0bd4d3041406ca65f9a0ef90`. See [the exact architecture and objectives](uab_interface_pilot.md) and [the frozen design](../../../../configs/multimodel/aspd_v3/experiment_e_gemma4_uab.json). Stage A trained for 128 dense updates with independent model adapters, shared 3,072-wide encoder and decoder trunks, self- and cross-reconstruction, symmetric InfoNCE, and native activation difference preservation. Stage B trained for 385 sparse updates from the frozen interface on the existing ASPD parameter objectives. All 4,202,496 accepted exposures were unique. The tensor counts, counting each shared replica once, are 214,102,016 trainable parameters in Stage A and 7,986,053,120 in Stage B.

On the two ordered Stage A calibration pools, the worst raw self-FVU across all layers was 0.6130, and average cross-FVU across layers ranged from 0.5924 to 0.6587 across model, pool and bank. Native difference relative squared error ranged from 0.6267 to 0.6323, with cosine 0.6341–0.6779. Matched retrieval top-1 ranged from 99.12% to 99.90%. The transition and active AuxK checks passed. Independent CPU replay loaded all 62 frozen tensors per rank from the terminal checkpoint and reproduced both recorded Stage B entry hashes bit for bit. The checkpoint is explicitly model-only and contains both interfaces and the physical factor banks.

## Fixed held-out comparison

All four measured 2,048-anchor pools had identical ordered anchor hashes across arms. The native common-input delta squared-energy sums matched exactly at 1,579,832.017699379 PRE and 351,153.0741709696 MID. Under this comparison, a larger relative error reflects a larger residual numerator. Centered step 385 matches sparse updates, centered step 513 matches cumulative exposure, and previous staged matches both.

| Arm | Effective dictionary PRE / MID | Top-decile firing PRE / MID | Activation FVU PRE / MID | Internal FVU PRE / MID | Delta-only error / energy PRE / MID | Next-token KL |
|---|---:|---:|---:|---:|---:|---:|
| Centered 385 | 713 / 704 | 81.86% / 76.74% | .822 / .879 | .619 / .690 | .142 / .278 | 8.872 |
| Centered 513 | 872 / 823 | 72.15% / 69.13% | .768 / .822 | .577 / .654 | .143 / .270 | 8.464 |
| Previous staged 513 | 362 / 466 | 90.79% / 81.32% | .724 / .790 | .560 / .628 | .188 / .280 | 8.215 |
| UAB interface 513 | 5,829 / 5,801 | 30.03% / 31.11% | .788 / .861 | .617 / .705 | .323 / .471 | 6.503 |

Bank effective sizes are held-out pool medians, top-decile shares are the pool maxima, and bank FVUs are the averaged registered readouts. Delta-only errors sum squared error and native energy on common reference inputs. Delta-only cosine was 0.8313 PRE and 0.7631 MID, versus 0.9278 and 0.8684 for centered 513. Full-dictionary delta error relative to native energy was 51.61 PRE and 55.00 MID, versus 45.08 and 56.96 for centered 513. The previous staged arm had 45.90 and 56.48. The full-dictionary and Delta-only columns refer to distinct predictions.

| UAB utilization | PRE | MID |
|---|---:|---:|
| Shared effective size, capacity 6,144 | 4,411 | 4,356 |
| Delta effective size, capacity 2,048 | 1,418 | 1,445 |
| Shared and Delta selections per anchor | 24 / 8 | 24 / 8 |
| Centered latent rank, reference / target | 44.67 / 44.82 | 44.47 / 44.64 |
| Centered signed-difference latent rank | 53.08 | 54.47 |
| Centered readout logit rank | 30.92 | 29.36 |

Utilization and rank values are medians over the common pools. Rank uses 64 sampled anchors, so its centered ceiling is 63. The comparable logit ranks for centered 513 were 2.74 PRE and 1.56 MID, and those for the previous staged arm were 1.91 and 1.99. Split utilization improved in Shared and Delta, including PRE Delta, where the centered control used an effective set of about 140.

## What failed

MID activation FVU was 0.861 against a 0.85 bank-level threshold. Individual projection warnings also persisted. Held-out L22 O FVU was 0.895 on the reference and 0.876 on the target, versus 0.760 and 0.777 for centered 513. Target L21 Down FVU was 0.843 versus 0.636 for centered 513. The same matched validation rows yielded pooled next-token KL of 6.503 versus 8.464 for centered 513, and pooled reconstructed NLL of 9.669 versus 11.429. Native NLL was 6.684 for each arm. Those functional replay gains coexist with weaker matrix and parameter-delta fidelity.

Larger effective feature use spreads a fixed number of selected writes across more components. This can create a learning-budget trade-off. The physical delta objective still reaches only the rank-one factors through detached support, so the loss cannot directly make the sparse readout prefer a feature that improves parameter-delta reconstruction. These are hypotheses for the observed trade-off. This pilot changes the interface, frozen representation, and input width of the sparse readout as a bundle and used one seed.

## Cost and artifacts

Slurm reported `COMPLETED`, exit code 0, at 05:11:54 Eastern on December 19, 2026. The two-B200 allocation lasted 43 minutes 58 seconds, or 1.466 B200 GPU-hours including setup, checkpointing, and evaluation. Median update durations were 0.873 seconds dense and 5.288 seconds sparse. Peak allocated GPU memory was 43.70 GB dense and 99.20 GB sparse per maximum observed rank. Sparse peak reserved memory was 100.68 GB. The terminal checkpoint accounted for 34.25 GB before its manifest. Reclaiming 66.32 GB of optimizer-only tensors from inactive DA3 job 55833938 preserved all its model tensors and both matched comparators.

| Artifact | SHA-256 |
|---|---|
| Held-out decision and raw measurement summaries | `02c459c496eb7eeaef676e7f5ee208dc924e9e5f97b66a5eef1d7d343a5ddce6` |
| Dense transition | `a4cf9504e62d06e5249fa48495d99113301f53a6cd4a918a0095d7d74e471148` |
| Training benchmark report | `9c616e7c40572627949f06c1ffdf63b929db15efa4b4f52c9b90e62d5c7cc138` |

The held-out artifact is `.codex_runtime/experiment-e-gemma4-em-assets/uab-admission-56001503/heldout.json` under the repository root. Training artifacts are under `work/out/multimodel/aspd_v3/experiment-e/training/job_56001503_pilot/` in the shared project directory. The held-out result supports using the interface as a research candidate. Its current reconstruction results do not qualify it for a 100M run.
