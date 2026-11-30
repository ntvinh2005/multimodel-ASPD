# Phase III · Behavior-first temporal retrieval

## Research question

Can Gemma 2 2B IT, SmolLM2 1.7B Instruct and Granite 3.3 2B Instruct reliably retrieve a date field as entity, event and field vary, and can that behavior support controlled circuit discovery? Phase III.1 is the behavioral admission test. Model-local Phase III.2, role and recombination tests, ASPD correspondence, and prospective mechanism prediction require an independently qualified common behavior.

## Evidence recovered before running

The A report establishes two local month-site dependencies across all three models. Gemma uses L15 Gate/MID:1117 → L15 Down/MID:7417 → L16 V/PRE:1529. SmolLM2 uses L08 Up/MID:1117 → L08 Down/MID:7417 → L10 K/PRE:1529. Granite uses L20 Gate/MID:1117 → L20 Down/MID:7417 → L22 V/PRE:1529. A2's Gemma L13 number-span message removal changed normalized Down/7417 by −0.07552 [−0.08459, −0.06727] in its first-month comparison. Numerical exchange did not clear the independent floor and matched controls. [Combined A/B/C evidence](https://github.com/ntvinh2005/multimodel-ASPD/blob/b311bafcf1eb92976c53099f3381e4496bbd3134/docs/multimodel/results/aspd_v31_parallel_mechanistic_discovery.md) · [A2 exact records](https://github.com/ntvinh2005/multimodel-ASPD/blob/30ea25921f3419f7962312edca0c8b5e24b3e194/docs/multimodel/results/aspd_v31_experiment_a2_number_month.md)

AB's archived Gemma November witness is anchor `508db0af726a3e8a8e6a22d1a71a6ca02345fcdf269dbcebf518dfa52fb031ef` at native source 11 and query 26. Across 24 independent families, restoring L15 Down/MID:7417 during L14 Down/MID:27 removal attenuated the late L22 H1 directional response by +0.001559 [0.001325, 0.001807] and the receiving MLP response by +0.000160 [0.000119, 0.000199]. This is selective mediation (E4) within a bounded native corridor under clean recipient routing. The L16 V/PRE:1529 bridge and content of the A write remain unresolved. B2 found causal contributions from Gemma L14 Down/MID:50 for January/February in written and ISO dates and Down/MID:1383 for written April. The ISO April test reached only 9/24 paired families. Restoring clean L22 V canceled the measured effect in 192/192 B2 replays. [AB exact records](https://github.com/ntvinh2005/multimodel-ASPD/blob/27452c080a8078b4839b575529fc75dfe4c7d31d/docs/multimodel/results/aspd_v31_experiment_ab_integration.md) · [B2 exact records](https://github.com/ntvinh2005/multimodel-ASPD/blob/ac7d70d0d13bd65e4bb64f4047c3833989feb4c7/docs/multimodel/results/aspd_v31_experiment_b2_month_specialization.md)

Prior native retrieval candidates are Gemma L22 H1, SmolLM2 L21 H2 and Granite L33 H27. The exact SmolLM2 June witness has source 15 and query 32. With an April distractor in a separate prompt, H2's attention mass on the unrelated month exceeded its date-source mass. Granite's qualified ISO-to-written content transfer had selective native L32 MLP restoration and late L33 H27 readout under fixed recipient routing. Reverse transfer failed its learned control. Example Granite written source anchor `cb9a60dbd561e21fd3458ee63cc66f287380fae4049c8f780cb31e699d4bc86e` is at native source 10 with query 26. The different archived anchors specify model-local witnesses. They supply candidates for future tests of selection. [Experiment B follow-up](https://github.com/ntvinh2005/multimodel-ASPD/blob/304870a5ad5563f0d77143ece3a9ee2f5cafb96e/docs/multimodel/results/aspd_v31_experiment_b_month_mechanism.md)

C2 found that MID:4089 responded to selected range forms and failed matched ordinal controls. T1 behavior supports boundary retrieval in Gemma and Granite under its tested protocol. T2's corrected Granite offset score was 99.5% literal and 90.4% across labels, while target dates were 96.5% and 54.9%. SmolLM2 always preferred label B in the archived 400 absolute-date label trials despite 200/200 literal absolute-date choices. This motivated diagnostic label scoring and a separate free-generation primary outcome for the present protocol. [C2](https://github.com/ntvinh2005/multimodel-ASPD/blob/5cf5aff1e3fd2528b3dd475cdc333fadc436effd/docs/multimodel/results/aspd_v31_experiment_c2_ordered_symbols.md) · [T1](https://github.com/ntvinh2005/multimodel-ASPD/blob/3d107d2bbbfb82bce772f10a347334cb1b1d48b9/docs/multimodel/results/deep_temporal_t1.md) · [T2 at the corrected commit](https://github.com/ntvinh2005/multimodel-ASPD/blob/85c22d3345067da2dda4c14e0c8384b96924f7df/docs/multimodel/results/deep_temporal_t2.md)

## Frozen design

The three registered models use frozen weights and tokenizers from the ASPD v3.1 step 61,036 reference contract. The checkpoint manifest SHA-256 is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. These are native forward passes. Any follow-on ASPD measurement must preserve the original joint three-model BatchTopK pools, separate PRE and MID banks, and existing OT and supernode settings.

Twelve discovery families share event and entity assignments across query counterfactuals and source format variants. Each L5 core context supports all 12 queries across two entities, two independent activities and three fields. Activities are unrelated so no arrival/departure chronology shortcut is required. All four source positions are correct equally often within each L5 core context. Stress tests reassign source dates by entity or event, edit one source field, add an unrelated record, or repeat a month. Single-source L1/L2 candidates include same-family external foils. Multirecord candidates include every distinct field value present. Mixed format at a single source uses its first scheduled date format, so it is not a unique mixed-format contrast at L1/L2. The prepared rows record character spans, native indices, anchor IDs at common exact boundaries, and all answer-token continuations. Unavailable common boundaries remain absent.

The prospective decision compares full teacher-forced literal ranking and deterministic free continuation. A qualifying model needs at least 80% on both. Each format, field and source-position stratum must reach 70%. At least half of core format-by-family contexts must answer the complete factorial correctly. One-variable query pairs with different correct values need at least 75% joint accuracy, and natural source-edit pairs need at least 70%. Both primary modes require positive paired 95% family-bootstrap lower bounds against each applicable shortcut. Controls include uniform candidate chance, source-free candidate priors, first/last source and frequency. At L5 the entity-only and event-only baselines pick the last matching record under their reduced query. The label protocol rotates each answer through every label and reports separate copying controls. Full log probabilities, length-normalized scores, strongest-foil margins, first generation tokens and format compliance remain available.

The hardware pilot used two discovery families before scaling. Its scores guided the throughput estimate. The full discovery uses all 12 families under the identical protocol, including the pilot families. The native free-continuation mode uses the same plain prefix as literal scoring. In pilot audit, SmolLM2 generated the EOS token first for all L3–L5 core cases. A prespecified diagnostic wraps the same user text using the pinned native chat template, with no changes to candidate values or the primary pass rule. It uses only discovery inputs.

Generated source and answer-query prefix pairs use the same backend and native input shape when checking causally masked source-state equality. This is a numerical control for the measured pairs. The comparisons do not test pre-query binding.

## Behavioral results

Core discovery accuracy is shown as percent. Values average 12 independent families. The 48, 144, 96, 288 and 576 core queries per model at L1–L5 are nested within those families. Each model scores 2,160 prompts including the stress variants. The label column averages every cyclic answer position. Literal ties split credit. Free generation requires semantic agreement with the first answer line. Additional text can lower format compliance, which is measured separately. A full date in response to a field-only query is a failure under the frozen field score.

| Level | Gemma literal / free / label | SmolLM2 literal / free / label | Granite literal / free / label |
|---|---|---|---|
| L1 · Single-date month | 100.0 / 97.9 / 100.0 | 100.0 / 18.8 / 81.5 | 100.0 / 100.0 / 99.2 |
| L2 · Single date, three fields | 99.3 / 95.1 / 99.8 | 100.0 / 18.8 / 65.5 | 100.0 / 88.2 / 98.1 |
| L3 · Entity-conditioned month | 100.0 / 83.3 / 99.0 | 69.8 / 2.1 / 50.0 | 100.0 / 97.9 / 99.5 |
| L4 · Entity and field | 99.7 / 77.4 / 96.5 | 88.2 / 3.5 / 53.6 | 98.4 / 66.0 / 91.3 |
| L5 · Entity, event and field | 89.8 / 66.0 / 85.2 | 49.8 / 2.4 / 31.2 | 78.4 / 47.7 / 65.0 |

The main contrasts show why averaged accuracy alone would give the wrong admission decision.

- **L3.** Granite passed discovery. Gemma's aggregate literal and free accuracies pass 80%. Its ISO free accuracy was 54.2%, the entity-change pair score was 72.9%, and its applicable source-field-edit pairs scored 50.0%. SmolLM2's 69.8% literal estimate has a 95% family interval of [58.9%, 81.3%]. Literal entity-change pairs were correct on both queries only 39.6% of the time.
- **L4.** All three models had high literal accuracy, including SmolLM2 at 88.2% [84.0%, 92.9%]. SmolLM2 scored 35.4% for literal correctness across all six queries in a context. Gemma and Granite scored 25.0% and 0% on the complete free-generation factorial. Correctly answered free day queries were 49.0% in Gemma and 0/96 for both SmolLM2 and Granite.
- **L5.** Gemma's literal score was 89.8% [85.9%, 93.3%], but all 12 query combinations were correct together in only 33.3% of format-by-family contexts. SmolLM2's 49.8% literal accuracy had a paired interval against the half-correct entity-only and event-only baselines that included zero. Event-change literal pairs were correct on both queries 81.6%, 22.2% and 64.8% for Gemma, SmolLM2 and Granite. Free-generation pair consistency was 54.2%, 1.0% and 35.1%.

All models copied standalone labels correctly at all tested option counts. L1/L2 form the parallel single-date label controls. Their larger SmolLM2 accuracy than L3–L5 shows that simple label copying by itself does not explain the retrieval pattern. In the same-shape numerical prefix check, eight audited pairs per model had zero observed residual drift at the completed source. This result neither establishes representational binding nor resolves cases with other input lengths.

The exact machine decision has no common L3–L5 level. No fresh behavior confirmation was opened. L6 and L7 were not tested. Full paired intervals, strongest-foil margins, prior contrasts, source-order and format stratification, single-date label comparisons and generation text are in the [measurement package](aspd_v31_phase_iii_assets/).

### SmolLM2 native chat diagnostic

On the same 1,152 core discovery prompts, the native chat template drove first-token EOS from 1,078/1,152 in plain completion to zero. This mode was developed separately after inspecting the two-family plain pilot. Its results are exploratory and do not change the qualification rule.

| Level | Plain → chat literal | Plain → chat free | Paired change in free accuracy, 95% family interval |
|---|---:|---:|---:|
| L1 | 100.0 → 100.0 | 18.8 → 85.4 | +66.7 pp [43.8, 85.4] |
| L2 | 100.0 → 97.2 | 18.8 → 72.9 | +54.2 pp [40.3, 66.0] |
| L3 | 69.8 → 91.7 | 2.1 → 37.5 | +35.4 pp [22.9, 47.9] |
| L4 | 88.2 → 94.1 | 3.5 → 45.8 | +42.4 pp [35.8, 48.6] |
| L5 | 49.8 → 57.0 | 2.4 → 24.8 | +22.4 pp [17.7, 27.3] |

Field errors persist after fixing EOS. At L4, chat-mode SmolLM2 gives the requested year in 95/96 attempts, the month in 36/96 and the day in 1/96. A strict supplementary string match counts the full correct source date on 89/96 SmolLM2 chat day queries and 89/96 Granite plain day queries. The same strict count is 40/96 for Gemma plain. These observations make it useful to test source selection and field extraction separately. An exactly copied date supplies a behavioral indication of source selection on that specific prompt. It supplies no internal binding or routing evidence. "What day" can also be read as a request for the full date. The study keeps those answers as failures under the locked field-only rule.

### Exact example prompts

In `discovery-00/L5/day_first/core/00/day`, the source places "Peter checked the ledger on 15 January 2034" among three other date records. The question asks what day it was when Peter checked the ledger. Gemma returns `15`, the required value. In `discovery-00/L4/day_first/core/00/day`, two records state Peter's 15 January 2034 and Olivia's 17 June 2026. Given the same question, SmolLM2 plain returns EOS, while SmolLM2 chat and Granite plain return `15 January 2034`. The latter select the correct record but return a full date. In `discovery-00/L3/month_first/core/10/month` the identical retrieval question about Olivia yields EOS in SmolLM2 plain and `June` in chat.

## Decision and remaining scientific questions

The tested benchmark gives **no independently qualified common compositional behavior**. The best compositional discovery result under the complete rule is Granite L3 alone. This study stops before common-level independent confirmation. The circuit and transfer inputs were separately sealed and no model inference or intervention used them.

There is no new evidence about the computational stages, physical ASPD components, cross-token routes, recombination, or reuse of A/B/AB in these prompts. Historical edges retain their archived scope. Semantic OT matching, causal response matrices, prospective baseline comparisons and the circuit workbench graph would require qualified new internal measurements. They remain unexecuted. No E2–E6 evidence is added in Phase III.1.

A revised prospective benchmark can test two-entity **whole-date selection** with unique paired dates and then **year extraction**, using each pinned native chat template. In the latter, ask explicitly for four digits. Give day-of-month its own unambiguous question and response constraint. Keep source orders and event assignments counterbalanced, use matched irrelevant records, and retain literal and free-generation gates and family-level switch checks. Freeze the design before measuring newly generated families. This targets the distinction between retrieving the right record and emitting the requested field. The current chat diagnostic alone cannot qualify it.

## Reproducibility

- [Progress, resource accounting and native readiness](aspd_v31_phase_iii_progress.md).
- [Prepared discovery dataset and tokenizer provenance](aspd_v31_phase_iii_assets/discovery-prepared/), [frozen machine decision](aspd_v31_phase_iii_assets/discovery-decision/), and [SmolLM2 chat diagnostic](aspd_v31_phase_iii_assets/chat-diagnostic-smol/).
- [Gemma raw scores and family intervals](aspd_v31_phase_iii_assets/discovery-gemma/) · [SmolLM2 raw scores and family intervals](aspd_v31_phase_iii_assets/discovery-smol/) · [Granite raw scores and family intervals](aspd_v31_phase_iii_assets/discovery-granite/).

Use the scorer pin `4e4562fa8ffbb1f379469bff00b196fae734e81e` and the [diagnostic commit](https://github.com/ntvinh2005/multimodel-ASPD/tree/ee754c9b20bf9c6efc74654518f3da430e29a71a) for the distinct branches. For the prepared corpus, use the inherited frozen reference config and pinned cached tokenizers. Each output path must be fresh. The existing wrappers add offline cache settings and verify the code and preparation seals; the main discovery wrappers were submitted with `--mem=12G`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cfg=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
python -m aspd.multimodel.cli.evaluate_phase3_temporal prepare \
  --config "$cfg" --split discovery --output /path/to/discovery-prepared
python -m aspd.multimodel.cli.evaluate_phase3_temporal screen \
  --config "$cfg" --model "$MODEL" --prepared /path/to/discovery-prepared \
  --output "/path/to/discovery-$MODEL"
python -m aspd.multimodel.cli.evaluate_phase3_temporal decide \
  --split discovery --screens /path/to/discovery-gemma /path/to/discovery-smol \
  /path/to/discovery-granite --output /path/to/discovery-decision
python -m aspd.multimodel.cli.diagnose_phase3_answer_format \
  --config "$cfg" --model smol --prepared /path/to/discovery-prepared \
  --plain /path/to/discovery-smol --output /path/to/chat-diagnostic-smol
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  tests/test_phase3_temporal.py tests/test_temporal_attention_edges.py \
  tests/test_deep_temporal_localization.py
```

The diagnostic command runs on its own pinned branch. The test suite above uses the final reporting branch and passed 23 tests. Raw JSONL records in the release use deterministic gzip. Use `sha256sum -c SHA256SUMS` at the asset root to verify the package. Decompress each `.jsonl.gz` to verify the exact original bytes against its sealed manifest. Reserved input payloads remain in their local prepared namespaces. Public manifests carry their hashes and the generator reproduces their plaintext rows from the same split and pinned tokenizers. Model outcomes for these splits are unavailable.

All seven jobs exited successfully. The four post-pilot jobs fit under 12 GiB host RAM each. The highest simultaneous project allocations were one B200 per model and 12 CPUs in aggregate. Total allocated B200 time was 12m57s.
