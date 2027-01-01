# Shared carry circuits and arithmetic transplantation

This study found a shared local conditional-carry computation in two independently trained addition transformers. Two- and three-hop pathways had evidence in seven models, and four-hop pathways in six. Adapting the M4 attention receiver and MLP relay to five answer positions improved exact carry answers in three weak models with frozen transformer weights. Omission and replay support a downstream causal dependency in the recipient. Transfer of the complete donor circuit remains unverified.

**The final hybrid was rejected.** It reached **60.50%** exact accuracy on carry examples in seed 3003, up **4.46 percentage points** [95% paired CI +3.55, +5.35] over the accepted policy. The two policies had identical overflow logits on all 10,240 test inputs and the same false-carry count. The hybrid's no-carry effect versus native had a lower confidence bound of **−1.07 pp**, outside the predeclared −1 pp tolerance. The previous accepted policy remains the result of record. [Final data](results/) · [Vietnamese executive summary](EXECUTIVE_SUMMARY_VI.md) · [Reproduction](REPRODUCE.md)

## Experiment design

The nat_v1 population comprises ten independently trained transformers adding two five-digit integers. In the archived format, the two operands precede six simultaneous answer queries. Exact accuracy requires all six digits, including leading overflow, to agree. The final general holdout deliberately balances seven arithmetic strata. Its pooled score estimates accuracy under that mixture.

The original four-site decomposition uses PRE, ATTN_WRITE, MLP_IN and MLP_WRITE with 1,024 components and target sparsity 32 per site. For physical matrix j in model m, the active rank-one contribution is `g_c · u_(m,j,c) · (v_(m,j,c)ᵀx)`, with native matrix input x for native reads. Operator identity includes model, layer, projection and context. The learned bias belongs to full matrix reconstruction. Equation 27, `E(b→a) = (∂e_a/∂e_b)e_b`, nominates signed first-order dependencies. Finite edits, held-out factorial tests, group blocks and restoration determine the causal scope of a result. [Source checkpoint audit](../toy_completion_v1/SCIENTIFIC_REPORT.md) · [Finite operator evidence](results/physical_edges.csv)

A historical fidelity refit brought all ten models above 95% native-accuracy retention. The distinct seed-2 decomposition used for the later circuit studies qualified nine, with M9 at 88.24%. Native probes indicated one-step carry in all ten and strong propagation in eight. Small effects in M7 and M8 leave their status as negatives unresolved. Historical single-feature Q1 failed. Q1a was 400/770 (51.95%), Q1b AUROC was 0.5375 and Q1c was 2/20 (10%). The original Q1d whole-population replication criterion remains unmet. The controlled pop_v1 group study achieved AUROC 1.0 on three dictionaries, with worst-model retention 82.8%, 76.2% and 72.4%. Nat_v1 compact groups also showed heterogeneous interactions. One M3 propagation group exceeded the sum of its singleton effects by 40.99 logits [99% CI 27.24, 55.20]. Other groups showed cancellation. [Attribution and controls](../toy_completion_v1/SCIENTIFIC_REPORT.md) · [Group and seed tests](../toy_distributed_v1/REPORT.md)

## Discovered circuits

| Endpoint | Model coverage | Evidence boundary |
|---|---|---|
| Native one-step carry | M1–M10 | Native intervention |
| Two- and three-hop pathway | M1, M2, M3, M4, M5, M6, M10 | Held-out pathway edits |
| Four-hop pathway | M1, M2, M3, M4, M5, M10 | Held-out pathway edits |
| Four-hop pathway with MLP relay | M2, M3, M4, M5, M10 | Receiver-to-relay tests |
| Incoming carry and propagate roles | M1, M2, M3, M4, M10 | Role-specific matched tests |
| Independent local generation | M2, M3, M4, M10 | Carry-absent generate tests |
| Exact connected local conditional carry | M4 digit 5, M10 digit 2 | Factorial, blocking and restoration |
| Complete four-position component circuit | None established | Remaining mixed-state gap |

The endpoints use distinct tests. The local conditional function under matched manipulations is `out = generate OR (propagate AND incoming)`. A column sum of 8 blocks, 9 propagates and 10 independently generates carry. M4 and M10 support the same local function with physically different coalitions. Earlier conditional tests in M3, M6 and M10 establish a narrower shared pathway across four held-out contrasts. [Pathway complexity](../toy_complex_v1/REPORT.md) · [Cross-model tests](../toy_cross_model_v1/REPORT.md) · [Coverage data](results/circuit_coverage.csv)

| Stage | M4 at digit 5 | M10 at digit 2 |
|---|---|---|
| Incoming carry | E1 token 10, L2 V c844, c731, c680 and earlier source writes. | E1 token 10. L2 up c1002 changes the L3 O c702 coefficient. |
| Transit and generation | E5 token 6, L2 K c942, c680, c731, c348, c141 for propagation. Earlier writes and values support generation through an extended query receiver. | E2 token 9. L2 V c244 and L3 V c680 change L3 O c139. The coalition includes L1 down and L2 K/V. |
| Conditional receiver | L2 O at token 12, c702, c755, c139, c693, c370, c918. | L3 O at token 12, c139, c702, c693. |
| MLP relay | L2 up c475, c713, c837 and gate c846, c837, c475 at token 12. | L3 up c846, c713, c475 and gate c846, c666, c475 at token 12. Finite O c139 → up c846. |

Prose layers are one-based. Tokens and CSV layers are zero-based. The direct M4 inventory has 54 archived occurrences, with 24 incoming senders, 18 transit operators, six attention outputs and six MLP operators. M4's independent-generation test used an extended receiver including O c117, c119 and c510. In M10, a receiver block removed 30.10 [30.03, 30.18] logits of kill-state interaction and replay restored 30.33 [29.97, 30.69]. The MLP group mediated 15.99 [15.82, 16.15] logits. Its restricted same-layer K/V combination did not qualify and earlier integration remains unresolved. [Circuit diagrams](results/figures/03_circuit_evidence.pdf) · [Physical operator roster](results/physical_operators.csv) · [Finite edge table](results/physical_edges.csv)

M4's global study localized propagation and generation across its four transit positions. Component replay yielded 2,297/2,592 exact overflows (88.62%) across all 162 logical state cells. Mixed precedence remained a failure. A bounded decisive-token K/V extension reduced key and value squared errors by 64.62% and 46.08%, yet fresh hard-cell confirmation fell from 57/256 with the archived group to 36/256 with the extension. Clean native K/V replay recovered 256/256. Native K/V replay over the other component edits recovered 156/256. Frozen support, rank-one coverage and reconstruction context limit the component-level explanation. The arithmetic-deciding token provided diagnostic oracle localization. [Four-transit study](../toy_m4_circuit_v1/REPORT.md) · [Decisive-token test](../toy_m4_decisive_v1/REPORT.md)

## From amplification to transplantation

| Intervention and recipient | Native → intervention exact carry | Matched result |
|---|---:|---|
| Native amplification, M6 | 99.10% → 95.39% | Shared sender at α=1.25 corrected 10 and corrupted 466. Matched random scored 91.67% and the model-specific candidate scored 72.24%. |
| Initial transplantation, 3003 | 35.28% → 33.99% | The later same-lineage pilot did not meet donor eligibility or show an enhancement. |
| Direct original M4, 3003 | 35.58% → 36.32% | +0.74 pp [0.53, 0.98]. Corrected 142 and corrupted 51. Matched random scored 35.68%. |
| Recipient ASPD reconstruction, 3003 | 34.85% → 35.06% | +0.21 pp [−0.21, +0.63]. Direct M4 scored 35.64%. |
| Donor-guided single position, 3003 | 35.14% → 38.07% | +2.93 pp [2.38, 3.47]. Direct 35.92%, adapted random 34.96%, scalar bias 36.74%. |
| Donor-guided five positions, 3001 | 39.44% → 47.30% | +7.86 pp [7.05, 8.77]. |
| Donor-guided five positions, 3002 | 46.74% → 61.96% | +15.22 pp [14.06, 16.41]. |
| Donor-guided five positions, 3003 | 34.81% → 54.72% | +19.91 pp [18.57, 21.13]. Corrected 1,658 and corrupted 435. |
| Robust context policy, 3003 | 34.57% → 62.37% | +7.16 pp versus accepted, with 192/512 false carries versus 63/512. Rejected. |
| Final hybrid, 3003 | 35.11% → 60.50% | +4.46 pp versus accepted and identical overflow. Failed the no-carry lower bound. |

Rates in each row come from the holdout for that experiment. Changes and correction counts are paired within a holdout. [Consolidated estimates and controls](results/historical_accuracy.csv) · [Accuracy and pathway figure](results/figures/02_evidence_and_interventions.pdf)

**Native amplification and direct injection.** Scaling clean native-read writes yielded no supported capability gain. Strong M4 and M10 offered little headroom. Direct injection of the original M4 rank-one operators into the matched weak architecture used live inputs and static support. Initially it lifted the local targeted overflow accuracy from 10.55% to 27.34%, versus 14.84% for matched random. In the fresh causal retest it produced 53/512 targeted true carries, versus 12/512 native, 27/512 random and 32/512 scalar bias. The two off-state interaction criteria did not jointly pass. Removing the injected transit or receiver groups reduced the benefit. The sender and relay were dispensable in that assay. M10's third layer made it incompatible with the two-layer recipients. [Amplification](../toy_amplify_v1/REPORT.md) · [Initial pilot](../toy_transplant_v1/REPORT.md) · [Original M4 injection](../toy_direct_transplant_v1/REPORT.md) · [Causal retest](../toy_transplant_verification_v1/REPORT.md)

**Recipient fitting and donor-guided adaptation.** Reconstruction-only ASPD fitting missed the selected-matrix digit agreement requirement (92.51% versus 95%) and did not establish a new causal path in the weak model. Donor-guided calibration instead regressed donor read coefficients on paired recipient activations and used centered Procrustes to align write vectors. The single-position static intervention raised true carry at sum nine from 18/512 to 298/512, with 138/512 false carries in the corresponding carry-absent cell. Receiver omission reduced true carry to 23/512 and relay replay had a smaller positive effect. Replaying either upstream path failed the full transfer criteria. [Recipient adaptation](../toy_recipient_adaptation_v1/REPORT.md) · [Donor-guided adaptation](../toy_donor_guided_v1/REPORT.md)

**Multi-position adaptation and robust gating.** A 60-configuration program found a stronger contrast-aligned receiver and relay intervention at five answer queries with a recipient-only joint gate. In seed 3003 it led matched expanded direct M4 by 15.09 pp. Receiver omission reduced matched true carry to 63/512. Receiver-to-relay replay supported both off-state contrasts. The accepted method also sacrificed 12.11 pp on one-step and 7.81 pp on mixed cases on its frozen holdout. An overflow-only oracle on earlier inputs provided a 39.13% exact ceiling for that restricted intervention. The later robust study changed only when and how strongly existing groups wrote. After 18 policies, the frozen candidate recovered one-step and mixed accuracy. All 129 additional false carries on its matched holdout occurred with the incumbent receiver off and the new receiver gate on. That result motivated the single fixed hybrid. [Multi-position study and two replications](../toy_transplant_ceiling_v1/REPORT.md) · [Robust context policies](../toy_transplant_robust_v1/REPORT.md)

## Final verification in seed 3003

The hybrid uses the accepted receiver and relay policy at query 12 and frozen `chain_with_positions` at 13–16. The same factors and norm reference were used. All five arms evaluated 6,144 carry problems, 1,024 no-carry problems and 512 additional matched six-state tuples (3,072 sequences). The inputs were sealed before scoring and checked against earlier recorded inputs. The native tensor hash was rechecked after the run. No calibration or policy search was repeated. The inference path consumes live recipient activations and frozen factors. [Protocol](PROTOCOL.md) · [Recount and input integrity](results/verification.json) · [Run freeze](results/raw/freeze.json)

| Cohort | Native | Accepted | Latest | Hybrid | Matched random | Hybrid − accepted, pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| No carry | 98.93% | 97.95% | 98.24% | 98.34% | 98.83% | +0.39 [−0.20, +0.98] |
| One step | 75.29% | 65.43% | 75.29% | 74.80% | 74.71% | +9.38 [+7.13, +11.72] |
| One hop | 46.97% | 58.79% | 61.62% | 60.74% | 42.19% | +1.95 [−0.49, +4.49] |
| Two hops | 14.55% | 49.02% | 46.97% | 45.41% | 15.14% | −3.61 [−5.96, −1.37] |
| Three hops | 3.52% | 47.46% | 52.05% | 47.95% | 3.42% | +0.49 [−1.46, +2.44] |
| Four hops | 0.20% | 52.44% | 68.07% | 64.16% | 0.68% | +11.72 [+9.77, +13.77] |
| Mixed | 70.12% | 63.09% | 70.41% | 69.92% | 67.29% | +6.84 [+4.39, +9.38] |
| All carry | 35.11% | 56.04% | 62.40% | 60.50% | 33.90% | +4.46 [+3.55, +5.35] |

The hybrid corrected 1,675 carry answers and corrupted 115 versus native. It corrected 588 and corrupted 314 versus accepted. Its matched-random advantage was +26.60 pp [25.54, 27.65]. The latest policy exceeded the hybrid by 1.90 pp [1.56, 2.25], with more false carry. Hybrid and random both met the 1% nominal magnitude tolerance at all 66,021 active general writes and all 33,186 active matched writes. [Exact and digit scores](results/final_cohorts.csv) · [Paired intervals and counts](results/final_paired.csv) · [Final holdout figure](results/figures/01_final_holdout.pdf)

| Arm | False carry at sum 9, incoming 0 | True carry at sum 9, incoming 1 |
|---|---:|---:|
| Native | 0/512 | 49/512 |
| Accepted | 61/512 | 435/512 |
| Latest | 196/512 | 467/512 |
| Hybrid | 61/512 | 435/512 |
| Matched random | 0/512 | 22/512 |

All five arms answered all four sum-eight and sum-ten cells correctly. Hybrid and accepted had identical bits for all 13 overflow logits and identical overflow predictions on the 7,168 general and 3,072 matched inputs. The paired true- and false-carry effects versus accepted were exactly zero. Relative to latest the hybrid removed 135 false carries [−30.27, −22.46 pp] and lost 32 true carries [−8.40, −4.30 pp]. [Six-state outcomes](results/final_truth_table.csv) · [Paired truth-table contrasts](results/final_truth_table_paired.csv)

On no-carry inputs, the point estimate was −0.59 pp versus native [−1.07, −0.20]. The lower confidence bound misses the locked −1 pp tolerance. The hybrid met all remaining criteria, including paired gains over the accepted method in one-step and mixed cases. Two-hop accuracy also regressed versus accepted. No other policy or recipient was evaluated in the final round. [Frozen decision](results/raw/result.json)

## Claims and limitations

| Claim | Supported result | Limitation |
|---|---|---|
| Shared native computation | Exact connected local conditional carry in M4 and M10, with wider coverage for long paths and individual roles. | Shared IDs alone provide no equivalence evidence. Global mixed-state logic in M4 remains incompletely localized. |
| Improved capability with frozen parameters | Accepted multi-position adaptation improved exact carry in all three weak recipients on held-out inputs and exceeded matched controls. | Evidence concerns the sampled weak checkpoints and six-query input format. Prefix-conditioned and autoregressive evaluations showed substantially lower accuracy. |
| Downstream causal dependency | Receiver omission, matched controls and receiver-to-relay replay support a downstream dependency in the weak recipient. | Upstream donor carry-detection and propagation transfer failed the required replay criteria. |
| Final hybrid | Same overflow and +4.46 pp exact carry over accepted. | Failed the no-carry precision requirement. The previous policy stays accepted. |

The results support local functional sharedness in the strong models and downstream adaptation in weak recipients. Alignment and intervention selection both mattered. The last experiment isolated the effects of changing selection and scaling below overflow with the same operator factors. Full donor circuit transfer remains unverified. [Publication figures](results/figures/) · [Reproduction and integrity](REPRODUCE.md)
