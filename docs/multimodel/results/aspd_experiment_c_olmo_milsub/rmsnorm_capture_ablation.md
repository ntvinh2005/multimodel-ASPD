# Experiment C.2 — RMSNorm capture boundary

The experiment tests whether the PRE capture after native RMSNorm contributed to C1-A's rapid concentration. The [training-path audit](matched_source_training.md#training-path-audit-against-the-successful-three-model-500m-run) located that concentration between steps 129 and 193. The comparison uses one matched initialization and the exact C1-A anchor schedule.

## Intervention

For model \(n\), layer \(\ell\), and native token \(t\), let \(h_{\ell,\mathrm{PRE},t}^{(n)}\) denote the input to `input_layernorm` and let \(\bar h_{\ell,\mathrm{PRE},t}^{(n)}=\operatorname{RMSNorm}_{\ell}^{(n)}(h_{\ell,\mathrm{PRE},t}^{(n)})\). The C2-A PRE packer concatenates the selected \(h^{(n)}\) tensors. C2-B concatenates the matching \(\bar h^{(n)}\) tensors at the Q projection inputs. Each arm's activation reconstruction target uses its corresponding tensor with the original per-anchor L2 normalization. This changes both the PRE encoder input and the PRE activation target.

| Item | C2-A | C2-B |
|---|---|---|
| PRE boundary | `input_layernorm` input | `self_attn.q_proj` input |
| Source | Fresh start from the C1-A initialization policy | Recorded C1-A, Slurm 54976577 |
| MID boundary | `mlp.gate_proj` input | Same |
| O physical target bank | PRE | Same |
| Frozen source layers | Gemma L9–L16 and SmolLM2 L8–L15 | Same |
| Trainer | Indexed reconstruction, chunks 1/1, FP32 AuxK with indexed score gradients | Same |
| Data | C1-A certificate, 4,884 pools and exact cumulative 90/10 schedule | Same |
| Budget | 1,221 steps and 10,002,432 accepted anchors if health checks pass | 321 measured steps before PRE pause |

The checked-in configuration pins C1-A's config, metrics, run manifest and review. Startup compares both full initial owner-state hashes, including local/shared encoders, activation decoders, rank-one factors and gate buffers. It also compares the shared-encoder digest, deterministic runtime, and Torch/CUDA versions. The same seed and initialization path are used. The historical run retained initial tensor hashes. The trainer verifies each of its 321 per-step ordered-anchor digests against C1-A and verifies every four-tokenizer pool against the original certificate.

The preflight records native RMSNorm inputs and outputs during the same forward pass. It then checks the alternate ASPD capture against these tensors and compares the exact MID, native matrix input and native matrix output tensors. Geometry summaries use 512 evenly spaced anchor ordinals from the first certified training pool. They include FP64 centered effective and stable rank, cross-document cosine, activation norm quantiles, coordinate outliers, channel RMS ratios and L2-target cosine and spectra.

## Measurement schedule

Baseline health observations retain the C1-A cadence. Extra logged optimizer steps 145, 161, 177, 209, 225, 241, 500 and 705 collect diagnostics without advancing the health streak. Scheduled steps are measured if reached. Encoder-only probe snapshots seal the local encoder, shared encoder/readout and gate-state buffers at steps 129, 193, 321 and 500, and at the stopping checkpoint. Complete recovery checkpoints follow the original verified rolling policy. The initial readout tensors are retained separately for drift measurements.

Fixed held-out replay uses two general and two related validation pools. Each pool has 2,048 exactly aligned anchors across the four pinned tokenizers. The existing validation sampler excludes the protected Open-ended Discovery confirmation documents. Both arms receive the same native token inputs. The loaded complete checkpoints supply per-window activation FVU, internal matrix FVU and AuxK loss and score-gradient coverage. The gradient measurement is at fixed support and frozen decoder state with respect to the normalized logits. Encoder snapshots supply comparable gate and representation probes without requiring Adam state or earlier factor tensors. The historical C1-A trajectory retained only the endpoint replay checkpoint. Held-out FVU at endpoints may therefore differ in exposure. Activation FVU uses each arm's own target geometry.

## Storage admission

The current audit across the four project roots measured 1,125,550,202,880 bytes. The conservative C.2 peak is 1,343,620,833,280 bytes, including live ledger, two recovery slots during replacement, held-out outputs, reserves and up to five sealed encoder probes. C.1's storage approval was scoped to that experiment. The C.2 trainer checks the authorized ceiling at startup and checks live headroom before checkpoint writes. The preserved checkpoints remain available for replay and recovery.

## Reproduction

Run the scripts from the clean C.2 worktree. Training needs the native-boundary receipt and a C.2-specific storage ceiling.

```bash
sbatch --parsable slurm/multimodel/aspd_v31_experiment_c2_preflight.sbatch \
  "$commit" "$c1_alignment"
sbatch --parsable slurm/multimodel/aspd_v31_experiment_c2_training.sbatch \
  "$commit" "$c1_alignment" "$c1_auxk_receipt" "$boundary_preflight" "$approved_storage_ceiling"
sbatch --parsable slurm/multimodel/aspd_v31_experiment_c2_evaluation.sbatch \
  "$commit" "$c2_terminal_report" "$c1_alignment"
```

The Workbench reads `rmsnorm_capture_workbench.json`. The exporter validates paired ordered anchor digests and uses measured rows. Missing observations remain explicit. The original C1-A stop, checkpoint and artifact checksums are recorded in the [matched source report](matched_source_training.md#recovery-and-provenance).

## Measured native preflight

Slurm job `55006487` completed on one B200 in 1 minute 39 seconds at commit `8c0f6a912d0a196f5b3bd7a643fd3d76f9ad003d`. On 512 paired anchors, Gemma and SmolLM2 both passed bitwise capture checks for the RMSNorm input/output, MID and all 56 physical matrix inputs and outputs per model. The initialized owner hash matched each historical C1-A hash, including the rank-one factors and decoders. The shared-encoder hash was `38f4ca6494e6c8345d825252dff5c4b7c87e766e258ab0cbf9e9d100a8216030`.

| Model | Mean of layer median activation norms, before → after | Mean layer effective rank of L2 targets, before → after | Mean layer stable rank of L2 targets, before → after | Range of layer median paired target cosine |
|---|---:|---:|---:|---:|
| Gemma | 165.24 → 80.29 | 210.99 → 163.22 | 15.81 → 13.73 | 0.929–0.961 |
| SmolLM2 | 179.59 → 10.34 | 215.04 → 133.94 | 17.57 → 9.07 | 0.848–0.906 |

The normalized targets lose effective rank across the eight selected layers on this probe. Paired target directions differ after removing scale, especially in SmolLM2. The comparison uses one training pool. It measures input and target geometry, while the dictionary-stability hypothesis requires the matched C2-A training trajectory.

The raw receipt is `/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c2-rmsnorm/evidence/job_55006487/boundary_preflight.json`. Its SHA-256 is `04d0b862f629a78a66075cfaaabc4474877f5a69d153bf4c7cab66a6dd202191`. The held-out input builder also assembled 8,192 four-way validation anchors from 28 unique documents. Held-out checkpoint scores remain pending.

The targeted CPU regression suite passed 58 tests. The initial Workbench production build and its 85 tests passed. The served build rendered the measured C1-A row, the PRE/MID selector and black-on-white controls in Chrome under dark browser preference.

## Interim matched training results

C2-A job `55144314` started on two B200s at execution commit `c41a790ad453c443d29ee56b82a162b19cf5f77b`. The C.2-specific approved ceiling was 1,360,000,000,000 bytes. The launch audit measured 1,125,634,506,752 bytes in use and projected a peak of 1,343,705,137,152 bytes, leaving 16,294,862,848 bytes of project headroom.

| Logged step | Accepted anchors | PRE effective size, after RMSNorm | PRE effective size, before RMSNorm | PRE top 1% firing share, after RMSNorm | PRE top 1% firing share, before RMSNorm |
|---:|---:|---:|---:|---:|---:|
| 65 | 532,480 | 1,568 | 2,644 | 19.60% | 12.30% |
| 129 | 1,056,768 | 2,338 | 1,460 | 19.19% | 32.48% |
| 193 | 1,581,056 | 101 | 597 | 89.71% | 51.28% |
| 257 | 2,105,344 | 47 | 575 | 100.00% | 51.31% |
| 321 | 2,629,632 | 45 | 669 | 99.78% | 48.87% |
| 385 | 3,153,920 | — | 911 | — | 41.46% |
| 449 | 3,678,208 | — | 1,100 | — | 36.79% |
| 500 | 4,096,000 | — | 1,249 | — | 33.63% |

Gate measurements use the training pool at the parameter state before the logged update. The step-500 observation is an extra diagnostic and does not update the health monitor. The recorded ordered-anchor SHA-256 matched on all 321 paired steps. The 32 MID activation and AuxK loss scalars matched exactly on every paired step, and the MID gate diagnostics matched at all six shared observations. There were zero repeated exposures through step 500.

At step 321, the post-RMSNorm arm recorded its third eligible PRE gate failure and saved a recovery checkpoint. The pre-RMSNorm arm passed the same check with a gate-failure streak of zero. It recovered about 14.8 times the entropy-based effective dictionary size at that matched exposure, with 32 positive selections per anchor in both arms. PRE had roughly 6,440 positive candidates per anchor after RMSNorm and 5,990 before RMSNorm, so the severe concentration arose with ample candidates and full average slot use. At step 129 the pre-RMSNorm arm had lower effective size and higher top-1% concentration than the control. The clearest treatment effect is the attenuation of the later severe concentration.

The controlled comparison supports a causal contribution of the PRE capture boundary to early collapse severity for this configuration and matched seed. The intervention jointly changes the encoder input and activation reconstruction target. The geometry probe shows a possible route through changed coordinate geometry. The relative roles of the two learning paths remain unresolved. These measurements concern Gemma and SmolLM2 in C1-A/C2-A. OLMo's earlier MID failure is outside the comparison.

The Workbench trace uses the first 500 complete rows of the C2-A `metrics.jsonl` under `/blue/thai/share/multimodel-ASPD/work/out/multimodel/aspd_v3/experiment-c2-rmsnorm/C2-A/job_55144314/` (SHA-256 `18c7b631b179f722790ddba1b23b6c877f07d062bd9a2b987e5f6daceec98e01`). Held-out checkpoint replay remains pending.

## C2-A endpoint and PRE/MID follow-up

C2-A paused after step 833 and 6,823,936 unique anchors with zero repeats. The recovery manifest matches the checkpoint's `COMPLETE` marker. Three consecutive gate alerts at steps 705, 769 and 833 came from MID. At step 833, MID effective size was 95.2 and its top 1% firing share was 89.85%. PRE effective size was 1,701.6 and its top 1% share was 23.96%.

C2-PreMid restores both capture boundaries from the executed `main500m_preparation_v1.yaml` at `6a677e4d6ccb45442cbdca875bc5652dc4165d2e`. PRE uses the input to `input_layernorm` on both models. MID uses the input to `pre_feedforward_layernorm` on Gemma and to `post_attention_layernorm` on SmolLM2. The encoder and L2-normalized activation targets use these tensors. Physical matrix inputs and outputs, bank assignments, initialization, ordered pools, runtime and health thresholds follow the matched pilot. Preflight checks the two explicit RMSNorm boundaries and all native matrix captures, and admission requires MID parity for each model.

The follow-up starts from initialization in its own `C2-PreMid` output directory and uses the same 1,221-step ceiling. Pass `pre-mid` as the last argument to both the preflight and training launchers above. Its training outcome remains unmeasured.
