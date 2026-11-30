# Phase III progress and resource admission

All times are Eastern Time on 2026-11-30. The lead holds the shared design and scheduler admissions. Three model analysts independently audited historical exact coordinates and native hooks without starting jobs or changing the benchmark. The scoring pin is `4e4562fa8ffbb1f379469bff00b196fae734e81e` on the Phase III worktree. The chat test uses its own worktree and pin `ee754c9b20bf9c6efc74654518f3da430e29a71a`. Runs have separate output directories under `.codex_runtime/phase-iii-artifacts-v1`.

| Stage | Gemma | SmolLM2 | Granite | Decision |
|---|---:|---:|---:|---|
| Two-family benchmark | 53461754 | 53461755 | 53461756 | All completed, 69/48/83 s. SmolLM2 and Granite lowered from 22 to 18 GiB host RAM in queue to fit the account memory limit. |
| Twelve-family discovery | 53463016 | 53463017 | 53463018 | One B200, four CPUs and 12 GiB RAM each. All started at 00:45:31. |
| Native chat diagnostic on the identical discovery rows | — | 53463345 | — | One B200, four CPUs and 12 GiB. Job depends on success of SmolLM2 discovery to prevent a fourth concurrent allocation. |
| Independent behavior confirmation | — | — | — | Requires a common discovery level L3–L5 that meets the original rule. |
| Circuit confirmation and prospective transfer | — | — | — | Separate preparations sealed, no model outcomes. |

The lead's scheduler check found 335 GiB already allocated in the `thai` QoS. Three new jobs at 12 GiB fit within its 375 GiB cap. The project cap is three simultaneously allocated GPUs and 24 CPUs. The old user-held job 53442818 had no allocation. No old measurement or job was changed during the full-discovery admission.

## Prepared seals

- Twelve-family discovery `9f399749ad8eec627643834abd28c1964236f8c81a62e8a4d18d63aa23b36b1e`.
- Circuit confirmation, 24 independent families `2e41cc42074ea1fdab828a0279ec1b6eab08d163e7fb1552e232c7e34c38b097`.
- Prospective target-model transfer, 24 independent families `5b66b9b85ba0662166b8ba2b2d682bcaaa2965815326cc7ab3750911f9df9c4f`.

The scoring command will only accept discovery or a common-level behavior confirmation supplied with a seal. Model-local circuit and prospective inputs use separate namespaces. Target-model intervention outcomes are unavailable until there is a tested source mechanism and a frozen prediction.

## Native discovery readiness

The lead prepares matched query-variable and source-assignment pairs at exact native coordinates. The preparation entry point requires a sealed independent all-model behavior pass at L3 or higher before admitting these pairs. The Gemma audit validated the reusable native attention and receiver replay fixtures on small models. The common Phase III CPU suite checks factorial balance, disjoint prompt strings, score normalization, full continuation scoring and native admission. No fresh frozen-model causal intervention is implied by fixture success.

The first permitted native study would benchmark two same-shape families. Score complete target and strongest-foil sequences, then nominate across all native layers using selected versus distractor messages and gradients. Treat those nominations as E0/E1. Run fixed-Q/K value edits and architecture-native routing edits separately. A K edit must prevent spillover to unrelated receivers and other grouped query heads. In Granite, L33 H27 shares its KV group with H24–26. Reuse native O and receiver-MLP restoration with measured same-shape disagreement and active/norm controls. SmolLM2's L21 retrieval candidate and L16 source operation are outside ASPD coverage. Preserve them as native nodes if a qualified experiment reaches them. Any ASPD decomposition uses new joint encodings at the new anchors.

## Closeout

All three main jobs succeeded at 12 GiB. Gemma finished at 00:48:33, SmolLM2 at 00:47:28, and Granite at 00:49:07. Process RSS was 5.62, 4.16, and 5.61 GiB. The SmolLM2 diagnostic ran at 00:49:10–00:50:12, with 4.13 GiB peak process RSS. All jobs exited 0:0. Slurm accounting gives 12m57s of allocated B200 time and a peak of three B200s and 12 project CPUs. See the [raw accounting rows](aspd_v31_phase_iii_assets/slurm-accounting.psv).

The frozen decision selected no common level. The chat diagnostic improved SmolLM2's output behavior and kept all three compositional levels below 80% free accuracy. The research stops at behavioral discovery. No Phase III intervention ran, and neither sealed circuit nor transfer cohort produced outcomes. [Behavior report](aspd_v31_phase_iii_temporal_retrieval.md)
