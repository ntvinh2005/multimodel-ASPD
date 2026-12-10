"""Exact canonical alignment and a deterministic 90/10 accepted-anchor pool plan."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import replace
from typing import Any

from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument
from aspd.multimodel.v3.experiment_c import ORDER
from aspd.multimodel.v3.production_stream import AlignedAnchorPool


def related_count(pool_index: int, pool_size: int = 2048) -> int:
    if pool_index < 0 or pool_size < 10:
        raise ValueError("invalid pool coordinates")
    return ((pool_index + 1) * pool_size) // 10 - (pool_index * pool_size) // 10


class MixedAnchorStream:
    """Merge two independently resumable streams with exact exposure accounting.

    The source corpora must already be deduplicated across domains and held-out
    prompt fingerprints. The training exposure ledger checks accepted anchor IDs.
    """

    def __init__(self, general, related, *, alignment_order=ORDER):
        for stream in (general, related):
            if stream.model_order != alignment_order or stream.sequence_length != 512:
                raise ValueError("domain streams must share the pinned alignment contract")
        self.general = general
        self.related = related
        self.model_order = alignment_order
        self.sequence_length = 512
        self.pool_index = 0

    def next_pool(self, *, pool_anchors: int = 2048) -> AlignedAnchorPool:
        if pool_anchors != 2048:
            raise ValueError("joint BatchTopK requires complete 2048-anchor pools")
        count = related_count(self.pool_index, pool_anchors)
        general = self.general.next_pool(pool_anchors=pool_anchors - count)
        related = self.related.next_pool(pool_anchors=count)
        if set(general.document_ids) & set(related.document_ids):
            raise ValueError("cross-domain duplicate document")
        offset = len(general.document_ids)
        inputs = {}
        for key in self.model_order:
            one, two = general.models[key], related.models[key]
            inputs[key] = replace(
                one,
                input_ids=one.input_ids + two.input_ids,
                attention_masks=one.attention_masks + two.attention_masks,
                anchor_document_indices=one.anchor_document_indices
                + tuple(i + offset for i in two.anchor_document_indices),
                anchor_token_indices=one.anchor_token_indices + two.anchor_token_indices,
            )
        pool = AlignedAnchorPool(
            general.anchor_ids + related.anchor_ids,
            general.document_ids + related.document_ids,
            inputs,
            tuple(
                {**d, "domain": label}
                for label, p in (("general", general), ("related", related))
                for d in p.source_observations
            ),
        )
        pool.validate(expected_anchors=2048, sequence_length=512, model_order=self.model_order)
        self.pool_index += 1
        return pool

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "pool_index": self.pool_index,
            "general": self.general.state_dict(),
            "related": self.related.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["version"] != 1 or state["pool_index"] < 0:
            raise ValueError("unrecognized mixed-stream cursor")
        self.general.load_state_dict(state["general"])
        self.related.load_state_dict(state["related"])
        self.pool_index = state["pool_index"]

    def recovery_databases(self):
        return {
            "stream_dedup.sqlite": self.general.dedup.path,
            "stream_dedup_related.sqlite": self.related.dedup.path,
        }

    def close(self) -> None:
        self.general.close()
        self.related.close()


def document_audit(rows, tokenizers, *, excluded_hashes: set[str] | None = None) -> dict:
    """Audit a supplied document manifest without materializing native activations."""
    policy = HashSplitPolicy(1000, frozenset(range(10)), frozenset(range(10, 20)), 0)
    excluded = set(excluded_hashes or ())
    documents: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    counters: Counter = Counter()
    for row in rows:
        if (
            row["domain"] not in {"general", "related"}
            or not row.get("source_uri")
            or not row.get("license")
        ):
            raise ValueError("every document requires a declared domain, source URI and license")
        doc = SourceDocument(row["id"], row["domain"], row["text"], row["id"])
        content = hashlib.sha256(doc.text.encode()).hexdigest()
        if doc.document_id in seen_ids or content in excluded:
            counters["duplicate_or_excluded"] += 1
            continue
        seen_ids.add(doc.document_id)
        excluded.add(content)
        split = policy.split(doc)
        aligned = align_canonical_text(
            doc.text,
            document_id=doc.document_id,
            source_group=row["domain"],
            tokenizers=tokenizers,
            model_order=ORDER,
            max_length=512,
        )
        result = aligned.report()
        counters[f"{row['domain']}/{split}/accepted"] += len(aligned.anchors)
        documents.append(
            {
                "id": doc.document_id,
                "content_sha256": content,
                "domain": row["domain"],
                "split": split,
                "source_uri": row["source_uri"],
                "license": row["license"],
                "accepted_anchors": len(aligned.anchors),
                "alignment": result,
            }
        )
    return {
        "schema_version": 1,
        "classification": "manifest_audit",
        "documents": documents,
        "counts": dict(counters),
    }
