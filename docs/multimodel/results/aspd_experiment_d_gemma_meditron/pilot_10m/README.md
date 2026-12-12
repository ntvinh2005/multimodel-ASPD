# Experiment D 10M pilot result

The Gemma–Meditron pilot completed **1,221 optimizer steps and 10,002,432 unique aligned training anchors** with zero repeated exposures. The four-pool, 8,192-anchor validation evaluation passed the frozen PRE and MID health and reconstruction criteria. The common-input parameter-difference diagnostic was poor on both domains. The 500M workflow was never submitted.

## Execution and recovery

| Stage | Slurm job | Result |
|---|---:|---|
| Two-rank engineering preflight | 55316461 | Exact next-update replay, checkpoint and Adam restoration, and source immutability passed. Report-alias publication failed after the canonical report was written. |
| Recovery from step 4 through step 500 | 55319377 | Both native-pool AuxK checks passed. The stage-500 checkpoint reached 4,096,000 unique anchors. The next stage stopped at storage admission. |
| Recovery from step 500 through step 1,221 and holdout | 55342783 | COMPLETED, exit 0:0. Ran from 19:15:04 to 20:45:07 EST on December 11, 2026, on two B200s at c0906a-s5. |

The execution commit was `36f0d5ee43cc5ce0affcc9c5133a01f399ee9aad`. Stage 500 used the same source checkpoints, aligned corpus, training configuration and optimizer lineage as the final stage. The final stage logged **1,415.9 anchors/s** under the trainer's throughput metric, with a **5.692 s** median update and **80.90 GB** peak allocated GPU memory per rank. Source model state hashes matched before and after pilot training on both ranks. Checkpoint write and load verification passed. [Trainer report](benchmark_report.json) · [Executed recovery launcher](resume-10m-after-55319377.sbatch)

The final stage initially projected **1,602,294,210,560 B** against a **1,600,000,000,000 B** project ceiling. Two completed historical corpus-build jobs produced byte-identical general-domain files. The duplicate was replaced with a hardlink only after verifying both files against their manifest SHA-256. Both paths still resolve to the same exact bytes and both related-domain streams retain their original contents. This recovered **8,325,898,240 B** of physical allocation and the resumed stage passed the unchanged storage admission.

## Dictionary trajectory

The numbers below come from training-pool diagnostics at the indicated logged steps.

| Step | PRE effective size | MID effective size | PRE top 1% firing share | MID top 1% firing share |
|---:|---:|---:|---:|---:|
| 65 | 2,321.9 | 2,304.3 | 13.49% | 13.22% |
| 129 | 1,880.1 | 1,594.2 | 24.74% | 28.28% |
| 193 | 686.6 | 972.8 | 45.23% | 36.23% |
| 321 | 771.2 | 874.7 | 43.10% | 39.74% |
| 500 | 1,396.9 | 1,457.7 | 30.00% | 29.07% |
| 705 | 1,708.6 | 1,511.6 | 24.55% | 27.43% |
| 833 | 1,894.9 | 1,670.3 | 20.64% | 23.31% |
| 1,221 | 2,321.3 | 1,817.8 | 17.49% | 22.54% |

Early effective-size alerts were retained under the original calibrated policy. The effective sizes recovered above 1,024 by the logged step-449 assessment and both banks still cleared the requirement at the final step. Running this Gemma pair with the historical residual capture and bank assignment tests the complete Experiment D recipe under one seed. It does not establish which individual change drove the recovery.

## Held-out qualification

Four complete mixed validation pools contained 7,373 general-domain and 819 medical-domain anchors. Both model owners produced matching support digests on each pool.

| Metric | PRE | MID | Frozen requirement |
|---|---:|---:|---:|
| Median effective dictionary size | 2,335.34 | 1,828.41 | ≥1,024 |
| Worst-pool top 1% firing share | 17.62% | 22.52% | ≤50% |
| Worst-pool top 10% firing share | 55.67% | 61.52% | ≤80% |
| Minimum positive firings per anchor | 32 | 32 | 32 |
| Mean activation FVU | 0.5577 | 0.5880 | ≤0.85 |
| Mean internal FVU | 0.5170 | 0.6235 | ≤0.85 |

FVU averages pool-level physical measurements across both owners and all applicable targets within each bank. The machine-readable export includes separate model means. [Summary and trajectory](pilot_summary.json) · [Raw holdout measurements](validation_1221.json.gz)

## Parameter-difference diagnostic

The evaluator used the same Gemma matrix inputs for the two frozen native matrices and the two sparse reconstructions. The diagnostic sampled 232 general and 28 medical anchors across the four validation pools. The relative squared error is the sum of squared operator-difference residuals divided by the sum of squared native operator differences. Both terms are computed on the same reference inputs and pooled across the corresponding bank's matrices.

| Domain | Bank | Relative squared error | Cosine with native difference |
|---|---|---:|---:|
| General | PRE | 127.76 | 0.105 |
| General | MID | 116.54 | 0.084 |
| Medical | PRE | 138.26 | 0.103 |
| Medical | MID | 109.93 | 0.100 |

A zero difference predictor has relative squared error 1. The pilot thus met the reconstruction and gate thresholds for the two underlying models while its reconstructed difference failed to approximate the much smaller native parameter difference on these sampled inputs. These measurements provide no basis for a successful medical-specific parameter-diffing or interpretability claim. The pilot used the original ASPD objective and evaluated one seed.

## Artifact verification

- Final recovery checkpoint manifest SHA-256 `18e6fdf45899733fe4204d052d7654ccc8bdd250697ec94840dac1aa8dcd3610`.
- Trainer report SHA-256 `8b3c4e65e0b54460263e2eb069edc207fde83ea544de8eb458eb59b7310d4e6c`.
- Uncompressed holdout report SHA-256 `24c0e2dd97668a59c942ec70b8394373824b9c1ec365b93ce79bf93ecf3ec7c8`.
- The summary records the physical checkpoint and raw artifact paths together with the immutable training and alignment digests.
