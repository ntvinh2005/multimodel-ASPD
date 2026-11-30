# Phase III.1b · Behavioral recovery and temporal mechanism discovery

Phase III.1b separates selecting a date record, extracting its year, and emitting the requested answer form. It uses Gemma 2 2B IT, SmolLM2 1.7B Instruct and Granite 3.3 2B Instruct under their native chat templates and the frozen ASPD v3.1 step 61,036 contract. The checkpoint manifest is `735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969`. The unfavorable Phase III.1 qualification and every old reserved cohort retain their original status. [Phase III.1](https://github.com/ntvinh2005/multimodel-ASPD/blob/ef8bc0e55d819f992f1813ebc16848473787ced5/docs/multimodel/results/aspd_v31_phase_iii_temporal_retrieval.md)

## Registered protocol and technical recovery

Use the [registered protocol](aspd_v31_phase_iii_1b_protocol.md) and its machine criteria. A qualifier needs 80% overall in both literal and free modes, 70% per format and source-position stratum, 75% on the matched query/assignment/order pairs, and a positive paired family confidence bound against every applicable shortcut. P2 also requires all four answers in at least half the contexts. The family, not the query or label rotation, is the independent unit. P3 uses unique candidate years except its explicitly labeled repeated-year diagnostic. The same complete candidate slate is used across all matched query variants. Source-free priors, the 25% or 50% uniform baseline in the relevant core tasks, first/last/nearest, and the two 50% partial-selection baselines in the 2×2 tasks are retained in the raw summaries.

The effort used one encoder contract, native rendered chat IDs and exact offsets. Granite's chat date is pinned to the native default message on November 30, 2026. Literal whole-date alternatives use the complete day-first answer. Generation accepts equivalent complete dates and scores bare-form compliance separately. A multi-date response with distinct values is ambiguous. A complete response on a year query is only evidence of correct source selection when all three date fields match the keyed record. A repeated year can be accurate without identifying the source.

The first Gemma and SmolLM2 launch attempts failed before scoring because an inherited seal helper used the same key as the phase-specific design hash. The corrected field, immutable input comparison and distinct output namespace preserved both attempts and all input rows. The earlier unstarted Granite request was held in the queue. The corrected two-family pilot completed for all models on RTX Pro 6000. Pilot answers also exposed a parser bug that rejected a unique date when the model embedded it in prose. The production parser accepts that answer semantically and marks it as non-bare. This correction implements the registered semantic requirement; the pilot rows, model inputs, thresholds and confirmation plan were held constant. No discovery score or holdout was used to change the rule.

The discovery seal `d496893b0beb8171da731eb06ec53df474d5bd9562aaadd5514cad17e7a64b96` covers 1,236 prompts in 12 families. Its input JSONL is byte-identical to the corrected hardware pilot preparation. The tokenizer audit finds the exact completed-source boundary in all three models for each prompt. The 2×2 input design covers all four query combinations for every core source. Shortcomings of the fixture include a day-first reference for all literal complete-date candidates, two query wordings of uneven grammatical polish, and a finite date parser. All raw responses and candidate probabilities are preserved for independent audits.

## Discovery results

Cells are literal / free semantic / rotated-label accuracy in percent. Each cell averages the same 12 independent families. Per-model confidence intervals, all baseline advantages, source-position strata and prompt-level errors are in the [sealed release](aspd_v31_phase_iii_1b_assets/).

| Task | Core queries per model | Gemma | SmolLM2 | Granite |
|---|---:|---:|---:|---:|
| P1 · Two entities, whole date | 96 | 100.0 / 100.0 / 100.0 | 92.7 / 100.0 / 73.2 | 94.8 / 99.0 / 93.8 |
| P2 · Entity and event, whole date | 192 | 90.6 / 99.5 / 92.1 | 57.8 / 71.9 / 34.6 | 86.5 / 92.2 / 76.0 |
| P3 · Single-record year | 36 | 100.0 / 91.7 / 94.4 | 100.0 / 100.0 / 93.8 | 100.0 / 27.8 / 100.0 |
| P3 · Two-entity year | 96 | 100.0 / 99.0 / 99.0 | 97.9 / 93.8 / 72.1 | 97.9 / 74.0 / 99.5 |
| P3 · Entity and event, year | 192 | 94.8 / 94.8 / 86.5 | 72.7 / 69.8 / 35.1 | 88.0 / 67.7 / 75.5 |
| P1 · Three-entity diagnostic | 144 | 99.3 / 100.0 / 100.0 | 81.2 / 97.9 / 45.9 | 97.9 / 98.6 / 91.0 |
| P3 · Repeated-year diagnostic | 96 | 100.0 / 99.0 / 82.3 | 100.0 / 99.0 / 75.0 | 100.0 / 44.8 / 97.9 |

- **P1 shows strong source selection in generation.** SmolLM2 answered all 96 core queries, all 24 entity reassignments and all 24 reordered queries in free mode. Its literal pair scores were 85.4% for an entity switch, 75.0% for a reassignment and **70.8% (17/24)** for a record-order reversal. The last comparison is below 75%. Gemma and Granite pass both modes. For an exact failed literal example, `phase31b-discovery-03/p1/mixed/reorder/00` produced the correct “February 10, 2009” in free mode, while the canonical day-first answer scored −6.801 versus −6.278 for the foil. This localizes the discrepancy to readout or scoring in that example, without showing which internal stage produced it.
- **P2 exposes the cost of selecting by two variables.** Gemma passes discovery. Granite falls just short on literal event-switch pairs at 74.0%, versus 85.4% in free mode. SmolLM2 falls short on both primary accuracies and every complete/switch comparison. It answered all four queries in 4.2% of literal and 8.3% of free contexts. SmolLM2's free errors were predominantly wrong source records, 52 of 54 errors on the core queries. Both literal and free had positive family-level advantages over the 50% entity-only and event-only baselines, but did not meet the compositional thresholds. This weakness remains when the requested answer is a whole date.
- **P3 separates record selection from numeric output.** The two-entity task passes for Gemma and SmolLM2. Granite has 97.9% literal accuracy and 74.0% free accuracy, with 17 numerically incorrect years outside the candidate records, seven invalid or ambiguous answers, and one wrong-record year in 96 core outputs. Its single-record free score is 27.8% despite perfect literal ranking. In `phase31b-discovery-00/p3_entity/day_first/core/00` it reported `0049` while its literal preference for `2049` was strong. This isolates a behavioral numeric-output failure without attributing it to an internal mechanism. On P3 event queries, SmolLM2 returned two exact correct full dates (a field-extraction failure), selected 52 other years in the source records, and reported four absent years. Granite's 62 free errors consisted of 43 absent years, 15 other-record years and four invalid/ambiguous answers. P3 event qualifies in Gemma only.

The 24-token generation limit yields a few incomplete dates, especially in Granite P2. For example, the response to `phase31b-discovery-00/p2/iso/core/01` ends with `2035-02-2` instead of a complete `2035-02-24`. It is scored invalid as emitted. The limit was registered before measurement. Two-record “mixed” prompts combine the two written conventions because ISO occupies the third scheduled position; ISO is tested in its own stratum.

## Decision and research recommendation

The machine decision is **Outcome E**. None of the meaningful tasks is eligible in all three models for independent behavioral confirmation. The experiment did not open new or old held-out outcomes or run frozen-model interventions. This is a failure to qualify the shared benchmark under the original joint rule. The result does not establish that the models lack source selection, and free P1 in particular supplies strong evidence that they can often select the correct source. The model-specific P2 and P3 failures give reasons beyond a single output-format artifact.

1. **Natural continuation is the priority for a new study.** Use continuations of ordinary records or narrative text where a later date mention refers back to an entity or event. Hold the continuation candidates fixed across assignments and source order, include same-length temporal and non-temporal foils, and separate pre-answer reference resolution from fixed-format string completion. Benchmark formats prospectively on fresh families. This reduces dependence on generic chat compliance and retains a real selection problem.
2. **Model-specific mechanistic work is independently viable.** Gemma passed all Phase III.1b primary discovery tasks. Its P2 is a concrete candidate for fresh model-local confirmation followed by routing versus content interventions. The resulting claim would be model-local until the same internal function is causally validated in other models.
3. **A stronger multimodel checkpoint is a separate decision.** More capable backbones could support an independently screened compositional behavior before decomposition, with greater training and alignment costs. Current results do not establish that this expense is necessary. A new checkpoint and training are outside this run.

No ASPD gate support, rank-one contributions, OT matches, or internal response matrices were measured in Phase III.1b. The [registered conditional native design](aspd_v31_phase_iii_1b_protocol.md) preserves the shared method and gates deployment on a sealed common independent pass. The CPU tests for its native head replay verify the intervention mechanics in a tiny model; they do not localize a trained-model circuit. No new model-local or universal mechanism claim is made.

## Reproduction and resources

The initial registration is commit `082649601eff81b995bdad325e759306377f3e28`. Corrected hardware pilot code is `c2f1d228e1af0576a38aa230d1e68803698e2549`. The full score and preparation pin is `0ad81cf0dda42850c9fc12e85b3abd4ee6b74ed1`. Source model and tokenizer provenance, split hashes, exact input IDs and generated suffixes accompany each released record. The decision checks SHA-256 seals, model coverage, complete-family counts and the registered thresholds.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cfg=configs/multimodel/aspd_v3/temporal_experiment_b_v2.yaml
python -m aspd.multimodel.cli.evaluate_phase31b_temporal prepare \
  --config "$cfg" --split discovery --output /new/prepared
python -m aspd.multimodel.cli.evaluate_phase31b_temporal screen \
  --config "$cfg" --prepared /new/prepared --model "$MODEL" --output "/new/$MODEL"
python -m aspd.multimodel.cli.evaluate_phase31b_temporal decide --split discovery \
  --screens /new/gemma /new/smol /new/granite --output /new/decision
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_phase31b_temporal.py \
  tests/test_phase31b_native.py tests/test_temporal_attention_edges.py
```

The scheduler wrapper is `slurm/multimodel/aspd_v31_phase31b_temporal.sbatch`. The successful pilot and discovery jobs used one RTX Pro 6000, two CPUs and 12 GiB host memory each. Full discovery process RSS was 5.48, 4.02 and 5.48 GiB. Peak GPU reservation was 5.39, 4.07 and 5.48 GiB for Gemma, SmolLM2 and Granite. Maximum simultaneous research allocation was three GPUs and six CPUs. The successful jobs used 9m46s of allocated GPU time. Including the two failed launch checks, total allocated GPU time was 10m15s and host CPU allocation was 21m28s in core-seconds. The held superseded job has no allocation. The CPU test command passed 19 tests. Verify the release using `sha256sum -c SHA256SUMS` under the asset directory. Decompress JSONL files to verify their original sealed hashes. [Raw Slurm accounting](aspd_v31_phase_iii_1b_assets/slurm-accounting.psv) · [Frozen Outcome E](aspd_v31_phase_iii_1b_assets/discovery-v4-decision/decision.json)
