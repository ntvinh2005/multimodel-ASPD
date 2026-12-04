"""Natural, document-disjoint sampling for open-ended ASPD discovery."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

from aspd.multimodel.v3.alignment import AlignmentError, align_canonical_text
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument
from aspd.multimodel.v3.induction import MODEL_ORDER, _alignment_payload

WORDS = re.compile(r"\S+")
SPLITS = {"discovery": 7000, "development": 1500, "confirmation": 1500}
CANARY = 256
SEED = 920361
DATASET = "open-ended-discovery-v1"
CONTEXT_WORDS = 36
CONTINUATION_WORDS = 8
MAX_NATIVE_TOKENS = 192
MIN_ALIGNED_CONTEXT = 12


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def discovery_split(document: str) -> str:
    bucket = int(digest(f"{SEED}:split:{document}")[:8], 16) % 100
    return "discovery" if bucket < 70 else "development" if bucket < 85 else "confirmation"


def heldout_policy(training) -> HashSplitPolicy:
    data = training.data
    return HashSplitPolicy(
        modulus=data.split_modulus,
        validation_buckets=frozenset(data.validation_buckets),
        test_buckets=frozenset(data.test_buckets),
        seed=data.split_seed,
    )


def sample(document: SourceDocument, tokenizers, *, split: str, row: int) -> dict | None:
    # Bound pathological long documents and choose an interior text window without labels.
    words = list(WORDS.finditer(document.text[:65536]))
    count = CONTEXT_WORDS + CONTINUATION_WORDS
    if len(words) < count:
        return None
    index = int(digest(f"{SEED}:window:{document.document_id}")[:8], 16) % (len(words) - count + 1)
    start = words[index].start()
    stop = words[index + count - 1].end()
    text = document.text[start:stop]
    proposed = words[index + CONTEXT_WORDS - 1].end() - start
    ident = digest(f"{DATASET}:{document.document_id}:{start}:{stop}")
    try:
        result = align_canonical_text(
            text, document_id=ident, source_group=document.source_group,
            tokenizers=tokenizers, model_order=MODEL_ORDER, max_length=MAX_NATIVE_TOKENS,
        )
    except AlignmentError:
        return None
    if any(model.truncated for model in result.tokenized.values()):
        return None
    by_boundary = {a.character_boundary: a for a in result.anchors}
    if len(text) not in by_boundary:
        return None
    nearby = [boundary for boundary in by_boundary if abs(boundary - proposed) <= 12 and boundary < len(text)]
    if not nearby:
        return None
    cut = min(nearby, key=lambda boundary: (abs(boundary - proposed), boundary))
    if sum(boundary <= cut for boundary in by_boundary) < MIN_ALIGNED_CONTEXT:
        return None
    final_anchor = by_boundary[cut]
    if any(by_boundary[len(text)].positions[m].token_index - final_anchor.positions[m].token_index < 3 for m in MODEL_ORDER):
        return None
    models = {}
    for model in MODEL_ORDER:
        tok = result.tokenized[model]
        offsets = tokenizers[model](text, return_offsets_mapping=True)["offset_mapping"]
        if len(offsets) != len(tok.input_ids):
            raise ValueError("native token offsets changed during preparation")
        models[model] = {
            "input_ids": tok.input_ids, "attention_mask": tok.attention_mask,
            "token_spans": offsets, "last_context": final_anchor.positions[model].token_index,
            "last_target": by_boundary[len(text)].positions[model].token_index,
        }
    alignment = _alignment_payload(result)
    alignment["anchors"] = [a for a in alignment["anchors"] if a["character_boundary"] <= cut]
    return {
        "example": {"example_id": ident, "group_id": document.document_id, "split": split,
                    "family": DATASET, "condition": "natural", "prompt": text[:cut]},
        "alignment": alignment, "models": models, "final_anchor_id": final_anchor.anchor_id,
        "required_boundaries": [cut], "target": text[cut:], "context_end": cut,
        "document": {"id": document.document_id, "source": document.source_group,
                     "row": row, "start": start, "end": stop},
    }


def prefix_pool_records(rows):
    """Remove continuation tokens from the gate inputs while retaining native positions."""
    for row in rows:
        native = {}
        for model, value in row["models"].items():
            end = value["last_context"] + 1
            native[model] = {key: value[key][:end] for key in ("input_ids", "attention_mask")}
        yield {**row, "models": native}


def pack(rows, limit: int):
    group, size = [], 0
    for row in rows:
        count = len(row["alignment"]["anchors"])
        if not 0 < count <= limit:
            raise ValueError("a sample exceeds the canonical pool budget")
        if group and size + count > limit:
            yield group
            group, size = [], 0
        group.append(row)
        size += count
    if group:
        yield group


def collect(dataset, training, tokenizers, *, canary: bool, max_rows: int, output: Path):
    from aspd.multimodel.discovery.open_ended_cache import seal
    from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
    from aspd.multimodel.v3.data import SQLiteDuplicateIndex

    targets = {"canary": CANARY} if canary else SPLITS
    selected = {split: [] for split in targets}
    counts = Counter()
    policy = heldout_policy(training)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with SQLiteDuplicateIndex(output / "window_dedup.sqlite") as duplicate:
        for index, record in enumerate(dataset):
            if index >= max_rows:
                break
            text = record.get("text")
            if not isinstance(text, str) or not text:
                continue
            source = str((record.get("meta") or {}).get("pile_set_name") or "unknown")
            ident = digest(text)
            document = SourceDocument(ident, source, text, str(index))
            if policy.split(document) != "test":
                continue
            # Disjoint compute-calibration and research cohorts on the same source stream.
            is_canary = int(digest(f"{SEED}:canary:{ident}")[:8], 16) % 100 < 8
            if is_canary != canary:
                continue
            split = "canary" if canary else discovery_split(ident)
            if len(selected[split]) == targets[split]:
                continue
            item = sample(document, tokenizers, split=split, row=index)
            if item is None:
                counts["ineligible_geometry"] += 1
                continue
            passage = item["example"]["prompt"] + item["target"]
            unique = duplicate.classify(SourceDocument(ident, source, passage, str(index)), split)
            if unique["status"] != "UNIQUE":
                counts[unique["status"]] += 1
                continue
            item["document"]["text_sha256"] = digest(passage)
            selected[split].append(item)
            if len(selected[split]) == targets[split]:
                print(f"Prepared {targets[split]} {split} documents by source row {index}", flush=True)
            if all(len(selected[label]) == n for label, n in targets.items()):
                break
    if any(len(selected[label]) != n for label, n in targets.items()):
        raise RuntimeError(f"Document budget exhausted: { {k:len(v) for k,v in selected.items()} }")
    files = []
    for split, rows in selected.items():
        name = f"{split}.jsonl"
        _write_jsonl(output / name, rows)
        (output / name).chmod(0o600)
        files.append(name)
    seal(output, {
        "dataset": DATASET, "dataset_id": training.data.dataset_id,
        "dataset_revision": training.data.dataset_revision, "source_rows_read": index + 1,
        "source_hf_split": "train", "aspd_document_split": "test", "seed": SEED,
        "alignment": "exact canonical prefix roundtrip", "split_sizes": targets,
        "rejections": dict(counts), "one_window_per_document": True,
        "sources": {split: dict(Counter(r["document"]["source"] for r in rows)) for split, rows in selected.items()},
    }, files)
