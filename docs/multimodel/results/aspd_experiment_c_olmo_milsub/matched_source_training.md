# Experiment C.1 — Matched source-model training

## Question and design

The prior representation audit found higher within-model diversity in OLMo on the sampled pools and a much closer cross-model representation match within the OLMo pair. Separately, the Experiment C checkpoint showed concentrated MID firing. C.1 tests whether the concentration recurs when two source pairs train from scratch under an otherwise matched protocol. The pair changes native layer widths, tokenization, representations and architecture together. A difference between the arms would motivate more specific causal tests of those factors.

| Setting | C1-A | C1-B |
|---|---|---|
| Frozen source pair | Gemma 2 2B IT and SmolLM2 1.7B Instruct | OLMo 2 reference and MilSub |
| Zero-based native windows | Gemma L9–L16, SmolLM2 L8–L15 | Both L7–L14 |
| Start | Fresh, seed 0 | Fresh, seed 0 |
| Accepted exposures | 10,002,432 across 1,221 updates | 10,002,432 across 1,221 updates |
| Training pool order | Common four-tokenizer intersection | Common four-tokenizer intersection |
| General / related | 9,002,189 / 1,000,243 | 9,002,189 / 1,000,243 |
| Encoder | Experiment C hierarchical v3.1, same shared-module initialization | Experiment C hierarchical v3.1, same shared-module initialization |
| Dictionary and BatchTopK | 8,192 per bank, K=32, 2,048 anchors per pool, four pools per update | Same |
| AuxK | Repaired FP32 dense product, indexed gradient support, coefficient 0.03125, TopK 2,048 | Same |
| Gate normalization | Per-anchor feature z-score | Same |
| Layer masking | None | None |
| PRE / MID matrices | Q, K, V, O / Gate, Up, Down | Same |
| Site grounding | Native inputs to Q and MLP Gate respectively | Same |
| Optimization | Adam, BF16 frozen sources, FP32 masters; original objective and gradient routing | Same |
| Runtime | Two B200 GPUs, model-owned, indexed primary reconstruction, backward chunks 1/1 | Same |

Native width-dependent packers, decoders and rank-one factors retain their actual dimensions. The shared encoder modules have matching shapes and are initialized with an isolated seed in each arm. Q-input and Gate-input grounding and O assigned to PRE are deliberate controls. Historical Gemma/SmolLM2 experiments used their original capture and O-to-MID assignment.

## Data and order

Both arms use the same checksummed, interleaved Experiment C corpus manifest. The original corpus audit established disjoint train and held-out document splits, deduplication and leakage screening. C.1 intersects all four fast-tokenizer canonical boundaries, validates round trips, and reads only the train document split when building training pools. Each fit pool is a contiguous general block followed by a related block sized according to the existing cumulative 90/10 rule. A CPU qualification pass hashes each four-model pool including its native token coordinates and ordered anchor IDs.

The unchanged pool is replayed from audited JSONL byte cursors, checked against the common certificate, and projected to the two model owners. Projection preserves its document and anchor order. Both arms maintain an exact exposure ledger, independent cursor state and verified rolling checkpoints. The check applies before either arm uses a pool. The two arms should be compared on the common measured exposure prefix if either meets the unchanged health-pause criterion.

## Admission and reading the results

The 2-pool local canary built 4,096 common anchors, with 3,687 general and 409 related. The digest of the two ordered full pool digests is `034d4f1fb04e9b8d8cab273c9fb24fb697779e014e89b4cdfc260730dc604513`. The full 4,884-pool CPU pass is a separate qualification. The two decoder widths require B200 AuxK forward and backward parity against the indexed reference at relative L2 tolerance 1e-5. Real frozen source capture is checked in each arm before optimizer construction.

The allocated-byte audit measured 951,481,913,344 bytes across the four project storage roots. Estimates per complete recovery checkpoint are 91,175,747,584 bytes for C1-A and 88,357,126,144 bytes for C1-B, including FP32 weights, Adam state, ledgers and staging overhead. The sequential plan retains the first arm's final or paused checkpoint while the second arm writes verified replacements. It projects a peak of 1,248,415,993,856 bytes with reserves and exceeds the 1 TB project limit by 248,415,993,856 bytes. The storage measurement is refreshed at launch and before checkpoint writes. Existing experiments' storage exceptions are separate.

The primary readouts are PRE and MID entropy-based effective dictionary size, concentration of firings in the top 1% and top 10%, dead features, activation FVU and internal FVU at matched exposures. The existing health pause is preserved. Terminating early under this gate is a measured outcome. Concentration in one pair on one paired seed cannot isolate high CKA, representation rank, native architecture or tokenizer differences as the causal factor.

## Reproduction

The explicit commit, alignment and AuxK receipt, and approved storage ceiling are launch inputs. Run the CPU alignment and inference-free AuxK templates before starting either arm. Run `aspd_v31_experiment_c1_training.sbatch` for C1-A and C1-B sequentially with a two-B200 allocation each. The launcher requires a clean source worktree and each arm checks the immutable evidence and live storage before the trainer can construct an optimizer. Use only a storage ceiling approved for this experiment.

```bash
sbatch --parsable slurm/multimodel/aspd_v31_experiment_c1_alignment.sbatch "$commit"
sbatch --parsable slurm/multimodel/aspd_v31_experiment_c1_auxk.sbatch "$commit"
sbatch --parsable slurm/multimodel/aspd_v31_experiment_c1_training.sbatch \
  C1-A "$commit" "$alignment" "$auxk_receipt" "$approved_bytes"
sbatch --parsable --dependency="afterany:$job_a" \
  slurm/multimodel/aspd_v31_experiment_c1_training.sbatch \
  C1-B "$commit" "$alignment" "$auxk_receipt" "$approved_bytes"
```

## Admission measurements and first launch

The full shared-corpus qualification completed in Slurm job 54971960 with 4,884 pools, 9,002,189 general anchors and 1,000,243 related anchors. The alignment file SHA-256 is `9c60bb1497cb784d030da7a887054306cd64c901203e46e862801a8d32f9ebbb`. The ordered pool digests hash to `2b64f6768fd60c55aab1bb7089fd056c9a25963e84f69f80ff058e4142b3bc26`.

The B200 AuxK canary completed in Slurm job 54971977. The maximum relative L2 error across the measured gradients was 8.3512e-7, below the prespecified 1e-5 tolerance. The receipt SHA-256 is `50de8fd66d7de32026cd6edcb39255e25459127b6a5687be169df10b6e98b1e4`.

The researcher approved a 1,260,000,000,000-byte ceiling scoped to C.1. The refreshed audit measured 951,484,293,120 bytes in use and projected a peak of 1,248,418,373,632 bytes for the two arms in sequence.

The first launches, 54975764 and 54975766, stopped before optimization. Fast tokenizer serialization included transient truncation state from the alignment call, so freshly loaded tokenizers failed the fingerprint check. On replay, all four original fingerprints matched after the first certified pool and that pool's SHA-256 matched the certificate. The startup check now applies the same alignment settings before fingerprinting. The retry verifies the exact two pinned prior receipts and each certified pool. The regression suite passed 55 tests, and both arm configurations verified the first four certified pools with freshly loaded tokenizers.

## Measured training outcome

Both arms reached a deliberate health pause and wrote a complete checkpoint before the 10,002,432-anchor target. The trainer exited with code 86 after checkpoint finalization, which Torch Elastic surfaced as Slurm `FAILED` with exit code 1. The run reports record `PAUSED_HEALTH_REVIEW`.

| Arm | Slurm job | Elapsed | Final step | Unique accepted anchors | Gate that triggered the pause |
|---|---:|---:|---:|---:|---|
| C1-A · Gemma + SmolLM2 | 54976577 | 00:40:44 | 321 | 2,629,632 | PRE firing concentration across steps 193, 257 and 321 |
| C1-B · OLMo Reference + MilSub | 54976578 | 01:08:35 | 641 | 5,251,072 | Effective dictionary size below 1,024 across steps 513, 577 and 641, with MID still below the floor at the pause |

The order digests match for every optimizer step in the 321-step common prefix. Both arms used the same initial shared-encoder digest `38f4ca6494e6c8345d825252dff5c4b7c87e766e258ab0cbf9e9d100a8216030`, alignment digest, AuxK receipt and runtime fingerprint. The ledgers recorded zero repeated exposures, and all four frozen source state digests matched at initialization and shutdown.

### Gate diagnostics

Effective dictionary size is the exponential of firing entropy within each diagnostic training pool, averaged across the four pools logged at that diagnostic step. A larger value indicates that firings are spread across more features. PRE and MID gates are each shared across both source models within an arm. Their duplicated per-model health readouts count once here.

| Step | C1-A PRE | C1-A MID | C1-B PRE | C1-B MID |
|---:|---:|---:|---:|---:|
| 1 | 667.7 | 1,192.8 | 1,765.7 | 1,451.8 |
| 65 | 1,567.8 | 1,517.6 | 1,310.6 | 1,363.7 |
| 129 | 2,337.6 | 2,618.3 | 1,778.3 | 1,450.6 |
| 193 | 100.7 | 1,784.8 | 1,213.7 | 1,216.8 |
| 257 | 47.3 | 1,218.4 | 713.5 | 819.2 |
| **321** | **45.2** | **1,274.7** | **806.7** | **801.7** |
| 385 | — | — | 822.6 | 763.3 |
| 449 | — | — | 841.9 | 771.8 |
| 513 | — | — | 957.8 | 834.3 |
| 577 | — | — | 1,011.6 | 942.4 |
| 641 | — | — | 1,067.9 | 950.0 |

At the matched step 321, the top 1% of C1-A PRE features accounted for **99.78%** of firings, compared with **39.30%** in C1-B PRE. C1-A had 7,608 of 8,192 PRE features marked recently dead. The low effective-size alert was advisory before 4,202,496 exposures. The sustained top-share violations could still trigger a pause in that interval. AuxK contributed nonzero loss in both arms by step 129, before C1-A's first severe PRE diagnostic at step 193.

C1-B's MID effective size increased from 834.3 to 942.4 to 950.0 across its three pause-eligible diagnostics. At step 641, its MID top-1% and top-10% firing shares were 36.55% and 71.98%, below their thresholds of 50% and 80%. Its PRE recovered above the 1,024 effective-size floor. The MID effective-size criterion was sufficient to pause the run.

### Reconstruction and interpretation

At matched step 321, mean activation full FVU was 0.871 for C1-A and 0.920 for C1-B across 32 readouts. Mean internal FVU was 0.864 and 0.677 respectively across 112 matrices. At C1-B's later stop, those means were 0.808 and 0.588. These are training diagnostics at the measured steps.

This matched run shows a stronger early concentration in the control pair's PRE bank. OLMo shows a milder MID threshold failure under the same protocol. OLMo-specific representation properties are therefore unnecessary for severe gate concentration in this setup. The affected bank and severity depend on the arm in this comparison. With one seed and source-specific widths, layer windows and input representations, the experiment cannot separate the effects of source architecture, composition, geometry and initialization of width-dependent parameters. The 10M comparison and independent held-out evaluation remain open.

### Recovery and provenance

Each checkpoint's `COMPLETE` marker matches the actual manifest digest. The report checked the three recovery database checksums per arm. No checkpoint reload was executed. Final checkpoint payloads occupy 87.67 GB for C1-A and 85.13 GB for C1-B. The observed allocated-memory peaks were 75.34 GiB and 69.04 GiB, respectively. Median step times were 5.84 s and 5.58 s.

Launch commit `b9a672a6942df1a39dbda7a92980042c6d8e77bf`. Raw inputs are `metrics.jsonl` and the `continuation_review_step_*.json` in each arm's job directory under `/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c1-matched/`. The comparison joins `step`, checks `ordered_anchor_ids_sha256` on that join, and reads the gate metrics from each row's `loss` object under `diagnostic/gate/{pre,mid}/{model}/`.

| Job directory | SHA-256 of metrics | SHA-256 of continuation review | Checkpoint manifest SHA-256 |
|---|---|---|---|
| `C1-A/job_54976577` | `87798db06eb956a20da44b51d03425b68a052ade05644d7edf57d0e0eefe52a2` | `d5330f40d7b8f3690da0929b6799d67c47eac4972835b6abe06ce755a94db73a` | `4bd29d4bff0970f44ef1014fc9b0f66364eadb32d0ef84c6a0ac47b6ce284545` |
| `C1-B/job_54976578` | `6d126ca61eaaf96886d5b99d8a1331307c2e8af1e73b98ff86f552c0562f4fce` | `41c33324d5c767b1268fd742affc04a57dea1a3ee6a89db904e3a9cda3cf38b2` | `c76214ec5020696330a78f3d49d41e4fce9935be0f6df8ee2db3bdf8cfc2b44e` |

## Training-path audit against the successful three-model 500M run

The reference is the Gemma–SmolLM2–Granite v3.1 run. Its initial segment used `6a677e4d6ccb45442cbdca875bc5652dc4165d2e`. It resumed from step 321 under the calibrated policy at `6b86a28f5d298440f844c9776ed668d3d843ce45`, then finished at step 61,036 under `5ca3b43326d77d4d46fa8605394c5e726f5b48b9`. The final report records 500,006,912 accepted anchors. Its local checkpoint manifest and complete marker both verify as `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The configuration extracted from the initial source commit hashes to `f7a6d87436304956ca0baca955ec2e0e929a7207142f57fc35362369822f63be`, matching the initial run manifest.

### Matched diagnostics and health-policy replay

At step 321, C1-A still produced about 6,440 positive PRE candidates and averaged 32 nonzero selections per anchor. Its 99.78% top-1% firing share means the same narrow feature set repeatedly won the pool-wide competition. The 500M reference at step 321 also averaged 32, with about 6,003 positive candidates and a 41.82% top-1% PRE share. Z-score normalizes across features within each anchor and leaves feature firing frequency across anchors unconstrained. Earlier experiments without z-score also documented candidate starvation, a different measured signature. The table compares equal training exposure. The historical run used a separate anchor stream.

| Logged training step | 500M effective PRE / MID | C1-A effective PRE / MID | C1-B effective PRE / MID |
|---:|---:|---:|---:|
| 65 | 2,478 / 2,462 | 1,568 / 1,518 | 1,311 / 1,364 |
| 129 | 1,955 / 1,913 | 2,338 / 2,618 | 1,778 / 1,451 |
| 193 | 775 / 880 | 101 / 1,785 | 1,214 / 1,217 |
| 321 | 856 / 836 | 45 / 1,275 | 807 / 802 |
| 513 | 1,810 / 1,562 | — | 958 / 834 |
| 641 | 1,990 / 1,617 | — | 1,068 / 950 |
| 1,221 | 2,364 / 2,188 | — | — |
| 61,036 | 3,297 / 3,419 | — | — |

Replaying the saved diagnostic rows through the same calibrated monitor produces `CONTINUE` at the old 500M step 321 and `CHECKPOINT_AND_PAUSE` at C1-A step 321 and C1-B step 641. In the 500M first segment, the older policy counted the shallow effective-size dip itself. The calibrated rule excludes that alert from the failure streak before 4,202,496 exposures. C1-A breaches the top-share safeguards even during that interval. C1-B passes the top-share safeguards at its stop and spends three eligible diagnostics under the effective-size floor.

### Executed differences

| Item | Three-model 500M | C.1 |
|---|---|---|
| Joint encoder | Gemma, SmolLM2, Granite. 26 packed tokens with separators. 517→512 adapter. | Two sources. 17 packed tokens with separator. 515→512 adapter. |
| Gemma and SmolLM2 layers and revisions | Gemma L9–L16, SmolLM2 L8–L15 | C1-A uses those exact layers and immutable revisions. |
| Gemma and SmolLM2 encoder input and activation targets | The native input to the attention-side RMSNorm for PRE and the native input to the MLP-side RMSNorm for MID. | Inputs to Q and MLP Gate respectively, after those RMSNorm operations in C1-A. C1-B takes the Q and Gate inputs under OLMo's native normalization order. |
| O projection target | MID, with 72 PRE and 96 MID targets overall. | PRE, with 64 PRE and 48 MID targets overall. |
| Training stream | Ordered pinned Pile stream with three-tokenizer exact prefix intersection. | Compiled 90% general / 10% related stream with four-tokenizer exact prefix intersection and projection onto each pair. |
| Reconstruction runtime | Dense with activation / matrix backward chunks 8 / 28. | Indexed with chunks 1 / 1. FP32 dense AuxK uses indexed support gradients. Deterministic algorithms are enabled. |
| Initialization and per-source activation/AuxK weight | Seed 0 via the standard constructor. Each source window is weighted by `0.5/24` within each bank. | Seed 0 with an isolated shared-encoder RNG. Shared initial weights match between C.1 arms. Each source window is weighted by `0.5/16`. |

The executed objective and optimizer configuration objects are equal across the historical run and both C.1 arms. They include (C=8192), (K=32), 2,048 anchors per pool, Adam with the same rates, full-dictionary activation FVU, per-anchor L2 target normalization, feature-axis z-score, ReLU, binary detached internal support, continuous activation codes and no layer masking. The encoder and BatchTopK source files are identical at the compared commits. Slurm accounting confirms B200 GPUs in both experiments.

The capture boundary is a direct input and target change. The learned packer receives the captured tensor before ASPD target normalization. The activation decoder target is separately L2-normalized, which removes a scalar norm and retains channelwise transformations from the native RMSNorm. Those two branches both inform the learned gate. In contrast, the registry's O-to-PRE move changes which detached support is consumed by O reconstruction and its internal-loss normalizer. The internal-loss branch has no direct gradient into the encoder, so the O-bank assignment alone lacks a direct gate-learning path under this implementation.

All three fresh trajectories first record nonzero AuxK at step 80. The differences in gate usage at step 65 already precede AuxK. The FP32 repair was validated against the indexed AuxK reference in the C.1 canaries. The historical dense AuxK runs within BF16 autocast and uses a different path, so the measured canary does not establish equivalence to the historical full optimizer trajectory. C1-A's PRE AuxK loss rises after the first severe concentration observation, while the PRE gate remains concentrated.

### Interpretation and audit checks

The strongest direct training differences are the data fed into the gate and the change from three source contributions to two in the joint encoder. The data order, RNG path and reconstruction kernels also differ. These changes are bundled in the recorded runs, so the trace identifies the form of concentration in C1-A while the initiating change remains unresolved. A historical two-model Gemma–SmolLM2 z-score run using the old capture and dense execution reached step 1,221 with effective PRE/MID sizes of 2,130/1,808. Severe concentration therefore depends on more than using Gemma and SmolLM2 without Granite. The earlier Experiment C OLMo run had MID effective size 220 at step 641 on its training pools compared with 950 in C1-B at the same step on its own pools. That within-pair contrast also varies several training factors.

The offline audit compared the executed YAML and run manifests, confirmed complete checkpoint provenance and inspected native capture placements plus gradient routing. It replayed the calibrated monitoring policy over the historical and C.1 JSONL rows. Ten CPU regression tests passed across C.1, indexed/dense projection parity and the AuxK loss/gradient checks. The kernel tests establish their tested local parity scope. The audit ran without optimizer updates or training submissions.

Historical training logs and manifests are retained under `/blue/thai/vinhnguyen1/aspd_v3/main500m_preparation_v1/runs/`. The run without a suffix supplies steps 1–321, `resume_step321_healthfix_6b86a28` supplies steps 322–1,221, and `resume_step16000_authfix_5ca3b43` supplies the final row. The separate successful two-source run is documented in the [historical root-cause report](../../aspd_v3_gate_collapse_root_cause_report.md).
