"""Prepare the Experiment C related-source order pilot from two pinned corpus receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import yaml

from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.cli.experiment_c_prepare_500 import MINIMUM_CORPUS, reference
from aspd.multimodel.v3.experiment_c import MILESTONES, ExperimentC
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef

PILE = "Wikipedia (en)"
WIKIMEDIA = "Wikimedia 20231101.en"
PILOT_STEPS = MILESTONES[0]
STEP_ANCHORS = 8192
PILOT_RELATED = PILOT_STEPS * STEP_ANCHORS // 10


@dataclass(frozen=True)
class Document:
    raw: bytes
    source: str
    split: str
    anchors: int

    @classmethod
    def load(cls, raw: bytes) -> Document:
        row = json.loads(raw)
        if (
            not raw.endswith(b"\n")
            or row["domain"] != "related"
            or row["source_group"] not in (PILE, WIKIMEDIA)
            or row["split"] not in ("train", "validation", "test")
            or type(row["accepted_anchors"]) is not int
            or not 0 < row["accepted_anchors"] <= 512
        ):
            raise ValueError("invalid Experiment C related-corpus row")
        return cls(raw, row["source_group"], row["split"], row["accepted_anchors"])


def interleave(train: list[Document]) -> list[Document]:
    """Preserve each source's order and allocate according to final anchor capacity."""
    pile, wiki = (deque(doc for doc in train if doc.source == src) for src in (PILE, WIKIMEDIA))
    pile_total = sum(doc.anchors for doc in pile)
    total = pile_total + sum(doc.anchors for doc in wiki)
    pile_used = used = 0
    ordered = []
    while pile or wiki:
        if pile and (not wiki or pile_used * total <= used * pile_total):
            doc = pile.popleft()
            pile_used += doc.anchors
        else:
            doc = wiki.popleft()
        ordered.append(doc)
        used += doc.anchors
    return ordered


def inputs(base: dict, expanded: dict) -> tuple[list[Document], list[Document]]:
    first = base["candidate_document_streams"]["related"]
    second = expanded["candidate_document_streams"]["related"]
    if (
        expanded["preserved_corpus_prefix"]["streams"]["related"]["sha256"] != first["sha256"]
        or expanded["preserved_corpus_prefix"]["streams"]["related"]["bytes"] != first["bytes"]
    ):
        raise PermissionError("expanded corpus does not declare the pinned related prefix")

    original, extra_pile = [], []
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    with Path(first["path"]).open("rb") as old, Path(second["path"]).open("rb") as new:
        for raw in old:
            if new.readline() != raw:
                raise PermissionError("expanded related stream changed an original byte")
            old_hash.update(raw)
            new_hash.update(raw)
            original.append(Document.load(raw))
        available = sum(
            doc.anchors for doc in original if doc.source == PILE and doc.split == "train"
        )
        for raw in new:
            new_hash.update(raw)
            if available < PILOT_RELATED:
                doc = Document.load(raw)
                if doc.source == PILE and doc.split == "train":
                    extra_pile.append(doc)
                    available += doc.anchors
    if old_hash.hexdigest() != first["sha256"] or new_hash.hexdigest() != second["sha256"]:
        raise PermissionError("related stream differs from its pinned capacity digest")
    if available < PILOT_RELATED:
        raise PermissionError("Pile-related control cannot cover the complete 10M pilot")
    return original, extra_pile


def pilot_sources(train: list[Document]) -> dict:
    counts: Counter[str] = Counter()
    doc_iter = iter(train)
    doc = next(doc_iter)
    remaining = doc.anchors
    wiki = [0]
    for step in range(1, PILOT_STEPS + 1):
        need = step * STEP_ANCHORS // 10 - (step - 1) * STEP_ANCHORS // 10
        while need:
            if not remaining:
                doc = next(doc_iter)
                remaining = doc.anchors
            take = min(need, remaining)
            counts[doc.source] += take
            remaining -= take
            need -= take
        wiki.append(counts[WIKIMEDIA])
    shares = [
        (wiki[i] - wiki[i - 64]) / (i * STEP_ANCHORS // 10 - (i - 64) * STEP_ANCHORS // 10)
        for i in range(64, len(wiki))
    ]
    return {
        "train_anchors_by_related_source": dict(counts),
        "wikimedia_share_range_over_64_steps": [min(shares), max(shares)],
    }


def prepare(config_path: Path, base_ref: EvidenceRef, expanded_ref: EvidenceRef, out: Path):
    config = ExperimentC.load(config_path)
    base, expanded = base_ref.load(), expanded_ref.load()
    revision = config.data["dataset_revision"]
    if (
        base["general_revision"] != revision
        or expanded["general_revision"] != revision
        or base["status"] != "BOUNDED_CAPACITY_AUDIT"
        or expanded["status"] != "BOUNDED_CAPACITY_AUDIT"
        or expanded["preserved_corpus_prefix"]["capacity_sha256"] != base_ref.sha256
        or any(
            getattr(config, attr)
            for attr in (
                "training_preflight_authorized",
                "pilot_training_authorized",
                "production_authorized",
            )
        )
    ):
        raise PermissionError("expected the reviewed authorization-free Experiment C configuration")

    original, extra_pile = inputs(base, expanded)
    train = [doc for doc in original if doc.split == "train"]
    if sum(doc.anchors for doc in train) != base["accepted_train_anchors"]["related"]:
        raise PermissionError("base train anchor total differs from the corpus audit")
    heldout = [doc for doc in original if doc.split != "train"]
    control = (
        [doc for doc in train if doc.source == PILE]
        + extra_pile
        + [doc for doc in train if doc.source == WIKIMEDIA]
    )

    outcomes = {}
    out.mkdir(parents=True, exist_ok=False)
    for arm, order in (("interleaved", interleave(train)), ("pile_control", control)):
        arm_dir = out / arm
        arm_dir.mkdir()
        train_capacity = sum(doc.anchors for doc in order)
        if train_capacity < MINIMUM_CORPUS["related"]:
            raise PermissionError("candidate cannot pass the existing 100M capacity requirement")
        stats = pilot_sources(order)
        if arm == "pile_control" and stats["train_anchors_by_related_source"] != {
            PILE: PILOT_RELATED
        }:
            raise AssertionError("non-Pile data entered the control's 10M prefix")
        stream = arm_dir / "related.jsonl"
        with stream.open("xb") as handle:
            for doc in (*order, *heldout):
                handle.write(doc.raw)
        pointer = {**reference(stream), "bytes": stream.stat().st_size}
        general = base["candidate_document_streams"]["general"]
        comparison = {
            "arm": arm,
            "maximum_optimizer_steps": PILOT_STEPS,
            "base_capacity": base_ref.model_dump(mode="json"),
            "expanded_capacity": expanded_ref.model_dump(mode="json"),
            "base_config_sha256": reference(config_path)["sha256"],
            "shared_general_stream_sha256": general["sha256"],
            "related_heldout_sha256": hashlib.sha256(b"".join(d.raw for d in heldout)).hexdigest(),
            **stats,
        }
        capacity = {
            "status": "RELATED_ORDER_PILOT_CAPACITY_CANDIDATE",
            "general_revision": revision,
            "supplemental_inputs": base["supplemental_inputs"],
            "candidate_document_streams": {"general": general, "related": pointer},
            "accepted_train_anchors": {
                "general": base["accepted_train_anchors"]["general"],
                "related": train_capacity,
            },
            "related_order_pilot": comparison,
        }
        write(arm_dir / "capacity.json", capacity)
        candidate = yaml.safe_load(config_path.read_text())
        candidate["data"]["related_source_manifest"] = str(
            arm_dir / "qualification/related_sources.json"
        )
        config_out = arm_dir / "config.yaml"
        config_out.write_text(yaml.safe_dump(candidate, sort_keys=False))
        ExperimentC.load(config_out)
        outcomes[arm] = {**comparison, "related_stream": pointer}
    write(out / "comparison.json", outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("base", "expanded"):
        parser.add_argument(f"--{name}-capacity", type=Path, required=True)
        parser.add_argument(f"--{name}-capacity-sha256", required=True)
    args = parser.parse_args()
    prepare(
        args.config.resolve(strict=True),
        EvidenceRef(path=args.base_capacity.resolve(strict=True), sha256=args.base_capacity_sha256),
        EvidenceRef(
            path=args.expanded_capacity.resolve(strict=True), sha256=args.expanded_capacity_sha256
        ),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
