# Production corpus review

| Domain | Proposed immutable source policy |
|---|---|
| General | `monology/pile-uncopyrighted@3be90335b66f24456a5d6659d9c8d208c0357119` has previously supplied processed anchor text. Reuse document provenance and screen the licensed subset. Labels such as “uncopyrighted” are insufficient by themselves. [Prior Experiment D audit](../results/aspd_experiment_d_gemma_meditron/README.md) |
| Medical | Reuse the pinned December 10, 2026 PMC OA inventory and article-level CC BY/CC0 records where appropriate. Restrict to benign, deidentified descriptive medical literature with no case narratives, contact fields or operational biological material. [PMC datasets and per-article licensing](https://pmc.ncbi.nlm.nih.gov/tools/textmining) |
| Financial | Curated English Wikipedia encyclopedic economics, accounting, public finance and market structure. Use selected stable page and revision IDs from the same dated dump as the sports selection. Exclude personalized recommendations and speculative instructions. [Wikimedia dumps](https://dumps.wikimedia.org/enwiki/) |
| Sports | Curated English Wikipedia rules, history and descriptions of conventional sports. Exclude hazardous instruction and operational extreme-sports advice. Freeze the manually reviewed page/revision allowlist. [Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) |
| Instruction | Human English threads from `OpenAssistant/oasst1@f8b2b76b6c50a1e01b8c2d0cf869513cb04e78b1`, Apache-2.0 dataset. Exclude synthetic, deleted and unsafe text and group by message tree. Measure English eligible capacity before adopting it. A supplementary licensed source requires review if capacity is insufficient. [Pinned OASST1 dataset](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/f8b2b76b6c50a1e01b8c2d0cf869513cb04e78b1) |

The source combination is a proposal. Finance/sports page inventories and instruction eligibility have no approved or measured capacity. Preserve author/license attribution and freeze hashes of all input files, segmented parent manifests and preprocessing rules.

| Domain | Train anchors | Calibration anchors | Validation anchors | Bounded observed train anchors |
|---|---:|---:|---:|---:|
| General | 80,845,210 | 6,554 | 6,554 | 32,273 |
| Medical | 5,052,826 | 410 | 410 | 26,564 |
| Financial | 5,052,826 | 410 | 410 | 0 |
| Sports | 5,052,825 | 409 | 409 | 0 |
| Instruction | 5,052,825 | 409 | 409 | 0 |

The bounded CPU run processed 96 general and 96 medical segments using all four pinned native tokenizers and zero source weights. It accepted 33,407 general anchors from 96 parents and 26,564 medical anchors from four parents. All eligible common boundary candidates were shared. Among reference tokenizer candidates excluded before the intersection were 56 and 12 prefix round-trip mismatches for general and medical respectively. Four medical parents give little corpus-scale evidence. The sample database used 6.41 MB for 59,971 anchors, about 107 MB per million. The observed 5.289 seconds including tokenizers gives 11.34k anchors/s. Linear extrapolation gives roughly 10.8 GB and 2.5 h for 101M anchors, excluding acquisition, screening, expanded provenance, I/O and changed text-length distributions. These are planning extrapolations only. [Sample receipt and sequence length histograms](cpu_corpus_sample.json)

Compose one UTF-8 JSONL file with `text,source,revision,license,domain`. For segmented input supply both `parent_document_id` and `segment_id`. Use one source namespace per original document collection and assign disjoint canonical spans in the source preprocessing. The store groups siblings in one split, rejects inconsistent provenance and duplicate normalized text globally, and excludes every sibling if any supplied segment contains a reserved literal. For cross-segment and paraphrase leakage, run a separate full-parent external screening before segmentation. Confirm benchmark identifier coverage and vetted near-duplicate exclusion. Literal exclusion alone establishes neither. [Schema and parent-level semantics](../../llama_four_aspd/DATA_PREPARATION.md)

Run these CPU-only commands after obtaining the source manifests and a storage budget:

```bash
CFG=configs/llama_four_aspd/experiment_f/main100m.json
python -m aspd.multimodel.llama_four.corpus_audit seal-exclusions --spec "$EXCLUSION_SPEC" --output "$EXCLUSIONS"
python -m aspd.multimodel.llama_four prepare --config "$CFG" --model-root "$MODEL_ROOT" \
  --input "$DOCS" --exclusions "$EXCLUSIONS" --output "$CORPUS" \
  --max-database-bytes "$DATABASE_BUDGET" --storage-root "$PROJECT_ROOT" --lustre-project-id "$PROJECT_ID"
python -m aspd.multimodel.llama_four.corpus_audit qualify --config "$CFG" --corpus "$CORPUS" --output "$CAPACITY_RECEIPT"
```

Repeat `--storage-root` across independent artifact roots. The exclusion spec binds separately reviewed Turner, new behavioral, localization, final confirmation and benchmark literals by path and SHA-256. Include both prompts and existing generated responses. The corpus qualification verifies deterministic domain counts against the exact exposure budget. Final behavioral evaluation and circuit confirmation examples stay outside train, calibration and validation. Capacity is **blocked** until the full corpus receipts and reviews exist.

The exclusion seal supports protected prompts, responses, preferred/foil continuations, message content and serialized chats. Curators supply actual template variants and a full-parent leakage review before segmentation. Percentages apply to accepted aligned anchors, including calibration and validation.
