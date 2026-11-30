# Phase III-N · Temporal source selection in natural continuation

**Decision.** The two-source written-date behavior N1 passed discovery in all three models. On 24 independent families it passed in Gemma and Granite. SmolLM2's 80.7% candidate accuracy and three counterfactual consistency scores fell below the frozen thresholds. No common task was admitted to trained-model circuit tracing. The reserved circuit and prospective datasets have exact-token preparations and no outcomes.

## Scope and previous evidence

The experiment uses Gemma 2 2B IT, SmolLM2 1.7B Instruct and Granite 3.3 2B Instruct under the frozen Multimodel ASPD v3.1 step 61,036 contract. The checkpoint manifest is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The forwards are native and use ordinary continuation prefixes. The original Phase III.1 and III.1b decisions remain unchanged. Phase III.1b recorded strong whole-date free generation and weak compositional record selection in SmolLM2. Its frozen P1 literal order-reversal criterion still failed. [Phase III.1](https://github.com/ntvinh2005/multimodel-ASPD/blob/ef8bc0e55d819f992f1813ebc16848473787ced5/docs/multimodel/results/aspd_v31_phase_iii_temporal_retrieval.md) · [Phase III.1b](https://github.com/ntvinh2005/multimodel-ASPD/blob/d272eb5cf9cd6e127ce6a9a40bcb73a21ebe60f3/docs/multimodel/results/aspd_v31_phase_iii_1b_temporal_recovery.md)

The reusable A motif includes Gemma L15 Gate/MID:1117 → L15 Down/MID:7417 → L16 V/PRE:1529, SmolLM2 L08 Up/MID:1117 → L08 Down/MID:7417 → L10 K/PRE:1529, and Granite L20 Gate/MID:1117 → L20 Down/MID:7417 → L22 V/PRE:1529. A2's Gemma native L13 number-span removal changed the normalized Down/7417 response by −0.07552 [−0.08459, −0.06727]. Donor numeral identity failed its numerical floor and learned/context controls. Treat the motif as measured structural sensitivity. The physical K/V roles of PRE:1529 differ. [Phase II synthesis](https://github.com/ntvinh2005/multimodel-ASPD/blob/a2ed7ff06e0641f18ef6b68ab34c8b5bbc126456/docs/multimodel/results/aspd_v31_next_stage_mechanistic_discovery.md) · [A2](https://github.com/ntvinh2005/multimodel-ASPD/blob/30ea25921f3419f7962312edca0c8b5e24b3e194/docs/multimodel/results/aspd_v31_experiment_a2_number_month.md)

AB restored the specific L15 Down/MID:7417 write during L14 Down/MID:27 removal. Under bounded source replay and clean recipient routing the restoration attenuated L22 H1 by +0.001559 [0.001325, 0.001807] and the receiving MLP by +0.000160 [0.000119, 0.000199] on the tested directional measures. The archived November witness has source 11 and query 26 at anchor `508db0af726a3e8a8e6a22d1a71a6ca02345fcdf269dbcebf518dfa52fb031ef`. The L16 V bridge is still unknown. B2 additionally supports Gemma L14 Down/MID:50 in written and ISO January/February, and Down/MID:1383 in written April. ISO April reached nine of the twelve required matched families. B2's late V restoration canceled the measured changes in 192/192 cases. Neither source selectivity nor query routing was isolated in these experiments. [AB](https://github.com/ntvinh2005/multimodel-ASPD/blob/27452c080a8078b4839b575529fc75dfe4c7d31d/docs/multimodel/results/aspd_v31_experiment_ab_integration.md) · [B2](https://github.com/ntvinh2005/multimodel-ASPD/blob/ac7d70d0d13bd65e4bb64f4047c3833989feb4c7/docs/multimodel/results/aspd_v31_experiment_b2_month_specialization.md)

The prior native candidates are Gemma L22 H1, SmolLM2 L21 H2, and Granite L33 H27, all outside their respective ASPD-covered layers. Granite's fixed-routing ISO-to-written effect exceeded its learned code control by +0.29793 at H27 and +0.18583 at the query MLP on the directional fraction readouts. Selective L32 MLP restoration attenuated +0.17303 and +0.07938. The reverse direction failed control. SmolLM2's source MLP result remains exploratory. In prior B, the clean same-batch identity was zero while Granite solo-to-batch V discrepancies reached 8.06e−5 in written and 1.32e−4 in ISO. This motivates separate identity and numerical-floor readouts. These are historical witnesses with their own exact prompts. [Native B evidence](https://github.com/ntvinh2005/multimodel-ASPD/blob/304870a5ad5563f0d77143ece3a9ee2f5cafb96e/docs/multimodel/results/aspd_v31_experiment_b_month_mechanism.md)

## Registered design and token coverage

Twelve discovery families produce 1,944 prompts per model. Each format-by-family core enumerates all referents with one fixed source context and candidate slate. Entity-date assignments rotate, record order reverses, and an irrelevant-record control changes a source that the current continuation does not reference. N3 independently changes both entity and event. N1 with 24 new families produces 480 confirmation prompts per model, including 96 core written prompts. Confirmation changes the record noun from “report” to “certificate” and uses new names, dates, and assignments drawn independently. The two wording construction families recur in both splits. Full corpus IDs and token spans are in the [dataset release](aspd_v31_phase_iii_n_assets/).

The registered gate requires at least 85% candidate accuracy, 70% in every position and written-format stratum, 75% at every required paired correctness readout, and a strictly positive paired family confidence bound versus each applicable shortcut. N3 requires all four choices correct in at least 50% of contexts. The independent unit is the semantic family. All 12 capitalized month names passed exact suffix, one-token, and text decode checks in each of 96 audited model/task/format/wording panels. Actual temporal prompts had full single-token coverage. Color controls shared one-token coverage. The 144 location prompts are evaluated in the separate sequence panel because Granite has two- or three-token choices in some slates. No month was removed based on tokenization or model behavior. [Frozen protocol](aspd_v31_phase_iii_n_protocol.md) · [Token audit](aspd_v31_phase_iii_n_assets/discovery-prepared/tokenization.json)

Each score records candidate logits, the corresponding full-vocabulary log probabilities, candidate-normalized probabilities, strongest-foil margin, and full-vocabulary rank. Rank counts vocabulary tokens with strictly greater logits. Tied candidate winners split credit. Greedy continuations are a separate diagnostic. On the confirmation sample of one core query per family and format, the emitted text begins with the intended month in 68.8%, 32.3%, and 63.5% of Gemma, SmolLM2, and Granite cases. The candidate readout tests relative preference between the offered months.

## Discovery results

Each cell is candidate-restricted percent, in Gemma / SmolLM2 / Granite order. N4 columns measure separate source formats with the same intended written-month continuations. Position- and family-level confidence intervals, natural margin shifts and all shortcut comparisons are in the raw summaries.

| Task | Written day-first and month-first | ISO | Mixed |
|---|---:|---:|---:|
| N1 · Two records | 100.0 / 93.8 / 100.0 | 100.0 / 68.8 / 100.0 | 95.8 / 83.3 / 100.0 |
| N2 · Three records | 100.0 / 60.4 / 100.0 | 100.0 / 48.6 / 97.2 | 100.0 / 70.8 / 100.0 |
| N2 · Four records | 99.0 / 47.9 / 97.9 | 99.0 / 43.8 / 95.8 | 93.8 / 53.1 / 95.8 |
| N3 · Entity × event | 90.1 / 41.1 / 82.8 | 91.7 / 33.3 / 92.7 | 79.9 / 36.5 / 87.5 |

For N3, the complete written factorial succeeds in 62.5%, 0%, and 41.7% of contexts. SmolLM2 succeeds in 6.2% of paired event switches and 11.5% of entity switches. Its accuracy is below the 50% entity-only and event-only baselines. Gemma alone clears the discovery gate for N3. Gemma and Granite clear N2 with both record counts. N1 is the only shared discovery candidate.

N5 color accuracy is **97.2%, 100%, and 100%**. Complete continuation scores for the location controls give **100%, 94.4%, and 100%**. These controls differ in wording, source form and value category. They support a feasible associative-recall baseline and do not identify a temporal mechanism or measure the cost of isolating temporal content under perfectly matched contexts.

## Independent N1 confirmation

Percentages average 24 independent families. Intervals in the first column are family-bootstrap 95% intervals. Baselines based on source position and fixed value score 50%. Source-free model priors score 46.9%, 49.0%, and 47.9%.

| Model | Candidate accuracy [95% CI] | Both correct after query switch | Both correct under reassignment | Both correct under reorder | Full-vocabulary rank 1 |
|---|---:|---:|---:|---:|---:|
| Gemma | 100.0 [100.0, 100.0] | 100.0 | 100.0 | 100.0 | 71.9 |
| SmolLM2 | 80.7 [72.9, 88.5] | 61.5 | 60.9 | 72.9 | 24.0 |
| Granite | 95.8 [90.6, 100.0] | 91.7 | 92.7 | 94.8 | 56.2 |

SmolLM2 stays above the source-free prior by +31.8 percentage points [21.4, 42.7] and above position shortcuts by +30.7 [22.9, 38.5]. It retains useful source sensitivity. Failures occur at both source positions (8 and 11 incorrect or tied selections). In an exploratory split of the confirmation cases, “The month on … was” gives 65.6% while “… dated in the month of” gives 95.8%. Those variants also differ in source sentence form and use distinct families. This comparison shows wording dependence without isolating the cause.

For witness `iiin-behavior_confirmation-00/n1/month_first/core/10` the context states that Umar's certificate was dated October 27, 2003 and Vera's June 14, 2010. The prefix ends “The month on Vera's certificate was”. SmolLM2 ranks October above June by 0.75 logit, with June at vocabulary rank 19. Two candidate months with exact one-token boundaries are present. Both first and last target positions produce other errors. Under homogeneous ISO, confirmation candidate scores are 95.8%, 68.8%, and 100%; the mixed-format scores are 91.7%, 88.5%, and 95.8%. These panels are descriptive. They do not establish abstract month representations.

## Research boundary and next target

The frozen confirmation decision contains no shared qualifying task. No trained-model native, rank-one, joint ASPD or OT measurements were opened in this phase. No Phase III-N graph or internal response matrix is asserted. The role of previous A, B/B2, AB, or late native heads in this behavior remains unresolved. Native code for equal-shape Q edits and a controlled month-V factorial was prepared on a [separate branch](https://github.com/ntvinh2005/multimodel-ASPD/tree/01b4423ca961cf2fd8ec90e46e11e00b86e912e2). CPU fixtures check the native replay and the two restoration identities. The code requires a sealed shared behavioral pass before it loads a model. It retains the complete clean attention denominator and source message context, and distinguishes isolated MLP replay from downstream output effects. The unchanged joint BatchTopK and Semantic OT implementations remain the required next stage for any admitted ASPD measurement.

The most promising next shared target is **ordinary non-temporal associative continuation** with controlled entity switches, independently permuted values and varied templates. It has stronger empirical support across all three models in these discovery controls than multi-source temporal retrieval. A separately registered natural-language induction study is an alternative if lexical association remains too template-dependent. The current data give no independent comparison of those alternatives. Gemma and Granite's successful written N1 confirmation also motivates a model-local temporal study, with restricted correspondence claims and no automatic expansion to N3.

## Reproduction and resource record

The behavioral implementation was pinned before measurement at `f83cbfcfb4b4068c471fd7f10b60db142e15a20d`. The raw score traces, pairwise margin changes, exact tokenizer boundaries, preparation seals, and machine decisions are [published together](aspd_v31_phase_iii_n_assets/). The discovery seal is `52d29fca92c57bbc447249c387d7deba6fa975472f9e6789d0d60538e5bb3939`. Reserved circuit and transfer payloads are reproducible from the split generator and stay local. Only their manifests and coverage summaries are published. No intervention outcomes exist for those splits.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cfg=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
python -m aspd.multimodel.cli.evaluate_phase3n_temporal prepare \
  --config "$cfg" --split discovery --output /new/discovery-prepared
python -m aspd.multimodel.cli.evaluate_phase3n_temporal screen \
  --config "$cfg" --prepared /new/discovery-prepared --model "$MODEL" \
  --output "/new/discovery-$MODEL"
python -m aspd.multimodel.cli.evaluate_phase3n_temporal decide --split discovery \
  --screens /new/discovery-gemma /new/discovery-smol /new/discovery-granite --output /new/discovery-decision
python -m aspd.multimodel.cli.evaluate_phase3n_temporal prepare --config "$cfg" --split behavior_confirmation \
  --freeze /new/discovery-decision --output /new/behavior-prepared
# Run screen independently for each model using --freeze /new/discovery-decision and /new/behavior-prepared.
# Run decide with --split behavior_confirmation and the three confirmation directories and the same freeze.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_phase3n_temporal.py
```

All nine jobs exited 0:0. The two-family pilots used one B200 each. Full discovery and behavior confirmation used one RTX Pro 6000 each, with two CPUs and 12 GiB host request. Discovery peak process RSS was 5.51, 4.05, and 5.52 GiB and CUDA reservation was 5.63, 3.88, and 5.30 GiB. Allocation peaked at three GPUs and six CPUs. Total allocated GPU time was 6m24s and CPU core-time was 12m48s. Three behavioral CPU tests and twelve native/reused replay CPU tests passed. [Slurm accounting](aspd_v31_phase_iii_n_assets/slurm-accounting.psv) · [Decision](aspd_v31_phase_iii_n_assets/behavior-decision/decision.json) · [Checksums](aspd_v31_phase_iii_n_assets/SHA256SUMS)
