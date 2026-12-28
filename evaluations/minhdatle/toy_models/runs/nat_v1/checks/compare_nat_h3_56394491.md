# Amortization & Mechanism Comparison (`nat_v1`, split=`confirmation`, Job `56394491`)

### 1. Overview & Activation FVU
| Metric                                  |        nat_joint_s0 |    nat_joint_K32_s0 |           nat_d4_s0 |    nat_h3a_outsite_C1024_K16_s0 |    nat_h3b_outsite_C1024_K32_s0 |  nat_h3_d4_outsite_C1024_K16_s0 |
| :-------------------------------------- | ------------------: | ------------------: | ------------------: | ------------------------------: | ------------------------------: | ------------------------------: |
| Sites                                   |             PRE,MID |             PRE,MID |             PRE,MID | PRE,ATTN_WRITE,MLP_IN,MLP_WRITE | PRE,ATTN_WRITE,MLP_IN,MLP_WRITE | PRE,ATTN_WRITE,MLP_IN,MLP_WRITE |
| Schedule                                |              staged |              staged |              staged |                          staged |                          staged |                          staged |
| Gate mode                               |              shared |              shared |              shared |                          shared |                          shared |                          shared |
| Int->Enc grad                           |                 0.0 |                 0.0 |                 0.0 |                             0.0 |                             0.0 |                             0.0 |
| Anchors                                 |                 all |                 all |                 all |                             all |                             all |                             all |
| Total C (per-site C)                    |      1024 (512/512) |      1024 (512/512) |      1024 (512/512) |      4096 (1024/1024/1024/1024) |      4096 (1024/1024/1024/1024) |      4096 (1024/1024/1024/1024) |
| Train time (min)                        |               191.5 |               191.8 |               169.4 |                           214.5 |                           214.7 |                           156.9 |
| Rules R1 / R2 / R3                      |               0/0/0 |               1/1/0 |               0/0/0 |                           0/0/0 |                           0/0/0 |                           0/0/0 |
| Act FVU (mean models & sites)           |              0.0338 |              0.0071 |              0.0441 |                          0.1097 |                          0.0689 |                          0.1216 |
| Act FVU [PRE] (mean over models)        |              0.0316 |              0.0026 |              0.0282 |                          0.0252 |                          0.0011 |                          0.0284 |
| Act FVU [ATTN_WRITE] (mean over models) |                   - |                   - |                   - |                          0.0162 |                          0.0091 |                          0.0410 |
| Act FVU [MID] (mean over models)        |              0.0360 |              0.0115 |              0.0600 |                               - |                               - |                               - |
| Act FVU [MLP_IN] (mean over models)     |                   - |                   - |                   - |                          0.0151 |                          0.0078 |                          0.0381 |
| Act FVU [MLP_WRITE] (mean over models)  |                   - |                   - |                   - |                          0.3824 |                          0.2575 |                          0.3790 |
| Act FVU worst (model, layer)            | 0.3049 (m10.PRE.L2) | 0.0315 (m10.PRE.L2) | 0.3038 (m10.PRE.L2) |        0.6270 (m7.MLP_WRITE.L0) |        0.4892 (m5.MLP_WRITE.L0) |       0.9918 (m10.MLP_WRITE.L2) |
| Query Act FVU (mean finite)             |              0.1599 |              0.0252 |              0.1873 |                          0.1982 |                          0.1181 |                          0.2440 |
| Query Act FVU worst (model, layer)      |  0.5363 (m1.PRE.L1) |  0.0830 (m2.PRE.L1) |  0.5830 (m3.PRE.L1) |       0.9241 (m10.MLP_WRITE.L0) |       0.6465 (m10.MLP_WRITE.L0) |        1.2284 (m4.MLP_WRITE.L1) |

### 2. Internal Matrix FVU (Overall & Physical Matrix Groups)
| Metric                             | nat_joint_s0 | nat_joint_K32_s0 | nat_d4_s0 | nat_h3a_outsite_C1024_K16_s0 | nat_h3b_outsite_C1024_K32_s0 | nat_h3_d4_outsite_C1024_K16_s0 |
| :--------------------------------- | -----------: | ---------------: | --------: | ---------------------------: | ---------------------------: | -----------------------------: |
| Int FVU overall (all pos, mean)    |       0.0165 |           0.0039 |    0.0183 |                       0.0085 |                       0.0041 |                         0.0102 |
| Int FVU [q/k/v] (all pos)          |       0.0032 |           0.0006 |    0.0026 |                       0.0012 |                       0.0006 |                         0.0021 |
| Int FVU [o_proj] (all pos)         |       0.0151 |           0.0044 |    0.0176 |                       0.0088 |                       0.0051 |                         0.0093 |
| Int FVU [gate/up] (all pos)        |       0.0240 |           0.0063 |    0.0279 |                       0.0165 |                       0.0085 |                         0.0198 |
| Int FVU [down_proj] (all pos)      |       0.0428 |           0.0080 |    0.0470 |                       0.0140 |                       0.0052 |                         0.0164 |
| Query Int FVU overall (mean)       |       0.0422 |           0.0138 |    0.0462 |                       0.0322 |                       0.0167 |                         0.0471 |
| Query Int FVU [q/k/v]              |       0.0850 |           0.0150 |    0.0735 |                       0.0326 |                       0.0155 |                         0.0848 |
| Query Int FVU [o_proj]             |       0.0149 |           0.0066 |    0.0190 |                       0.0133 |                       0.0068 |                         0.0120 |
| Query Int FVU [gate/up]            |       0.0179 |           0.0074 |    0.0229 |                       0.0141 |                       0.0082 |                         0.0193 |
| Query Int FVU [down_proj]          |       0.0814 |           0.0369 |    0.0921 |                       0.0940 |                       0.0496 |                         0.1135 |
| Query Int FVU median (mean models) |       0.0250 |           0.0100 |    0.0310 |                       0.0193 |                       0.0101 |                         0.0270 |
| Query Int FVU median (worst model) |       0.0383 |           0.0292 |    0.0735 |                       0.0416 |                       0.0204 |                         0.0713 |
| Query Int FVU median [pool gate]   |       0.0250 |           0.0100 |    0.0310 |                       0.0193 |                       0.0101 |                         0.0270 |

### 3. Functional Faithfulness (All Matrices Replaced)
| Metric                               | nat_joint_s0 | nat_joint_K32_s0 |   nat_d4_s0 | nat_h3a_outsite_C1024_K16_s0 | nat_h3b_outsite_C1024_K32_s0 | nat_h3_d4_outsite_C1024_K16_s0 |
| :----------------------------------- | -----------: | ---------------: | ----------: | ---------------------------: | ---------------------------: | -----------------------------: |
| Clean accuracy (mean)                |       0.9828 |           0.9828 |      0.9828 |                       0.9828 |                       0.9828 |                         0.9828 |
| Replaced / clean [frozen] (mean)     |       0.7634 |           0.9529 |      0.7521 |                       0.8696 |                       0.9755 |                         0.8633 |
| Replaced / clean [frozen] (worst)    |  0.4872 (m9) |      0.7922 (m9) | 0.5356 (m2) |                  0.5703 (m9) |                  0.8649 (m9) |                    0.5244 (m9) |
| Replaced / clean [pool gate] (mean)  |       0.7634 |           0.9529 |      0.7520 |                       0.8695 |                       0.9755 |                         0.8627 |
| Replaced / clean [pool gate] (worst) |  0.4871 (m9) |      0.7924 (m9) | 0.5354 (m2) |                  0.5701 (m9) |                  0.8648 (m9) |                    0.5228 (m9) |

### 4. Interpretability & Dictionary Health
| Metric                                |    nat_joint_s0 | nat_joint_K32_s0 |       nat_d4_s0 | nat_h3a_outsite_C1024_K16_s0 | nat_h3b_outsite_C1024_K32_s0 | nat_h3_d4_outsite_C1024_K16_s0 |
| :------------------------------------ | --------------: | ---------------: | --------------: | ---------------------------: | ---------------------------: | -----------------------------: |
| Effective size [PRE] (eff / C)        |     41.8 (8.2%) |    104.1 (20.3%) |    58.7 (11.5%) |                  89.9 (8.8%) |                160.0 (15.6%) |                    98.3 (9.6%) |
| Effective size [ATTN_WRITE] (eff / C) |               - |                - |               - |                345.3 (33.7%) |                387.0 (37.8%) |                  454.4 (44.4%) |
| Effective size [MID] (eff / C)        |   130.3 (25.4%) |    151.7 (29.6%) |   189.6 (37.0%) |                            - |                            - |                              - |
| Effective size [MLP_IN] (eff / C)     |               - |                - |               - |                343.0 (33.5%) |                438.9 (42.9%) |                  486.1 (47.5%) |
| Effective size [MLP_WRITE] (eff / C)  |               - |                - |               - |                  20.6 (2.0%) |                  41.7 (4.1%) |                    29.6 (2.9%) |
| Dead share [PRE] (dead / C)           | 87.5% (448/512) |     0.6% (3/512) | 81.8% (419/512) |             75.8% (776/1024) |               1.8% (18/1024) |               85.4% (875/1024) |
| Dead share [ATTN_WRITE] (dead / C)    |               - |                - |               - |                0.5% (5/1024) |                0.8% (8/1024) |                  0.0% (0/1024) |
| Dead share [MID] (dead / C)           |   5.7% (29/512) |     0.0% (0/512) |    0.2% (1/512) |                            - |                            - |                              - |
| Dead share [MLP_IN] (dead / C)        |               - |                - |               - |                0.6% (6/1024) |                0.8% (8/1024) |                  0.6% (6/1024) |
| Dead share [MLP_WRITE] (dead / C)     |               - |                - |               - |             67.6% (692/1024) |             55.5% (568/1024) |               87.1% (892/1024) |
| Top-10% firing share [PRE]            |           0.970 |            0.732 |           0.873 |                        0.926 |                        0.786 |                          0.942 |
| Top-10% firing share [ATTN_WRITE]     |               - |                - |               - |                        0.598 |                        0.540 |                          0.498 |
| Top-10% firing share [MID]            |           0.630 |            0.607 |           0.537 |                            - |                            - |                              - |
| Top-10% firing share [MLP_IN]         |               - |                - |               - |                        0.608 |                        0.517 |                          0.488 |
| Top-10% firing share [MLP_WRITE]      |               - |                - |               - |                        0.999 |                        1.000 |                          1.000 |
| Active L0 / anchor [PRE]              |            7.98 |            31.97 |            7.99 |                        15.96 |                        31.99 |                          15.86 |
| Active L0 / anchor [ATTN_WRITE]       |               - |                - |               - |                        15.98 |                        31.99 |                          16.00 |
| Active L0 / anchor [MID]              |            8.01 |            32.00 |            8.00 |                            - |                            - |                              - |
| Active L0 / anchor [MLP_IN]           |               - |                - |               - |                        16.01 |                        31.99 |                          15.99 |
| Active L0 / anchor [MLP_WRITE]        |               - |                - |               - |                        16.00 |                        32.00 |                          16.06 |
| Active L0 / anchor [sum over sites]   |           15.99 |            63.97 |           15.99 |                        63.95 |                       127.97 |                          63.91 |
| Labeled features AUROC>=0.9 (total)   |  48/1024 (4.7%) | 134/1024 (13.1%) |  42/1024 (4.1%) |               85/4096 (2.1%) |              194/4096 (4.7%) |                107/4096 (2.6%) |
| Labeled features [PRE]                |          32/512 |           80/512 |          31/512 |                      43/1024 |                     105/1024 |                        73/1024 |
| Labeled features [ATTN_WRITE]         |               - |                - |               - |                      11/1024 |                      29/1024 |                         8/1024 |
| Labeled features [MID]                |          16/512 |           54/512 |          11/512 |                            - |                            - |                              - |
| Labeled features [MLP_IN]             |               - |                - |               - |                      19/1024 |                      43/1024 |                        11/1024 |
| Labeled features [MLP_WRITE]          |               - |                - |               - |                      12/1024 |                      17/1024 |                        15/1024 |
| Cells with a feature (all families)   |          49/226 |           80/226 |          43/226 |                      104/226 |                      151/226 |                        113/226 |
| Cells covered [carry1+prop+nine+ans]  |           25/93 |            25/93 |           23/93 |                        57/93 |                        77/93 |                          71/93 |
| Cells covered [token]                 |           13/13 |            13/13 |           13/13 |                        13/13 |                        13/13 |                          13/13 |
| Cells covered [BA]                    |          11/120 |           42/120 |           7/120 |                       34/120 |                       61/120 |                         29/120 |
| Cells covered [carry1]                |           10/12 |            11/12 |           10/12 |                        11/12 |                        12/12 |                          12/12 |
| Cells covered [prop]                  |             5/5 |              5/5 |             5/5 |                          5/5 |                          5/5 |                            5/5 |
| Cells covered [nine_below]            |             6/6 |              0/6 |             6/6 |                          6/6 |                          6/6 |                            4/6 |
| Cells covered [answer]                |            4/70 |             9/70 |            2/70 |                        35/70 |                        54/70 |                          50/70 |

### 5. Universal Mechanism / Cross-Model Alignment & Q1
| Metric                                     |       nat_joint_s0 |   nat_joint_K32_s0 |          nat_d4_s0 | nat_h3a_outsite_C1024_K16_s0 | nat_h3b_outsite_C1024_K32_s0 | nat_h3_d4_outsite_C1024_K16_s0 |
| :----------------------------------------- | -----------------: | -----------------: | -----------------: | ---------------------------: | ---------------------------: | -----------------------------: |
| N_eff mean (pooled firing features)        |              6.146 |              5.620 |              6.391 |                        4.992 |                        5.032 |                          5.561 |
| N_eff mean (write-weighted pooled)         |              8.429 |              8.409 |              8.735 |                        8.404 |                        7.706 |                          8.291 |
| N_eff mean [PRE] (write-weighted)          |        7.37 (9.40) |        7.32 (9.65) |        7.59 (9.39) |                  5.43 (9.42) |                  5.88 (9.58) |                    7.59 (8.76) |
| N_eff mean [ATTN_WRITE] (write-weighted)   |                  - |                  - |                  - |                  4.86 (7.45) |                  4.69 (6.87) |                    5.42 (7.78) |
| N_eff mean [MID] (write-weighted)          |        5.87 (7.46) |        4.67 (7.17) |        6.05 (8.08) |                            - |                            - |                              - |
| N_eff mean [MLP_IN] (write-weighted)       |                  - |                  - |                  - |                  4.91 (7.61) |                  4.87 (7.12) |                    5.43 (7.93) |
| N_eff mean [MLP_WRITE] (write-weighted)    |                  - |                  - |                  - |                  7.06 (9.14) |                  6.37 (7.26) |                    4.85 (8.70) |
| Write Spearman within-group (mean)         |              0.887 |              0.947 |              0.883 |                        0.877 |                        0.871 |                          0.855 |
| Write Spearman across-group (mean)         |              0.781 |              0.913 |              0.785 |                        0.755 |                        0.766 |                          0.767 |
| Write Spearman gap (within - across)       |              0.106 |              0.034 |              0.098 |                        0.122 |                        0.105 |                          0.088 |
| Write Spearman gap [PRE] (in / out)        |  0.030 (0.93/0.90) |  0.015 (0.95/0.94) | -0.013 (0.90/0.91) |            0.048 (0.89/0.84) |            0.018 (0.92/0.90) |             -0.041 (0.82/0.86) |
| Write Spearman gap [ATTN_WRITE] (in / out) |                  - |                  - |                  - |            0.211 (0.82/0.61) |            0.175 (0.84/0.66) |              0.172 (0.82/0.65) |
| Write Spearman gap [MID] (in / out)        |  0.183 (0.84/0.66) |  0.054 (0.94/0.89) |  0.209 (0.87/0.66) |                            - |                            - |                              - |
| Write Spearman gap [MLP_IN] (in / out)     |                  - |                  - |                  - |            0.176 (0.85/0.67) |            0.144 (0.84/0.70) |              0.161 (0.85/0.69) |
| Write Spearman gap [MLP_WRITE] (in / out)  |                  - |                  - |                  - |            0.053 (0.95/0.89) |            0.085 (0.88/0.80) |              0.059 (0.93/0.87) |
| Q1a control cells / used share             |  13, 0.6840 (FAIL) |  13, 0.4409 (FAIL) |  12, 0.5679 (FAIL) |            12, 0.5543 (FAIL) |            13, 0.5079 (FAIL) |              13, 0.5348 (FAIL) |
| Q1b within-feat AUROC (n_feat/neg)         | 0.6250 (4/8, FAIL) | 0.5781 (4/8, FAIL) | 0.9688 (2/4, FAIL) |          0.6458 (6/12, FAIL) |         0.5188 (10/20, FAIL) |             0.8125 (4/8, FAIL) |
| Q1b pooled AUROC (all families)            |             0.8684 |             0.4079 |             0.8173 |                       0.7607 |                       0.6333 |                         0.8978 |
| Q1c negative used rate (neg pairs)         |   0.0000 (8, FAIL) |   0.2500 (8, FAIL) |   0.2500 (4, FAIL) |            0.3333 (12, FAIL) |            0.2000 (20, FAIL) |               0.2500 (8, FAIL) |
