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

Training measurements and scheduler IDs will be recorded after admission and execution.
