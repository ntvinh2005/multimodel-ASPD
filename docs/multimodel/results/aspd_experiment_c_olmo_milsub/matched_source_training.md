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
