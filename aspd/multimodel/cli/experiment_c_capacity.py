"""Measure a pinned Pile prefix under a prospective disjoint domain screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import chain, islice
from pathlib import Path

from aspd.multimodel.cli.experiment_c_corpus_audit import pile_prefix, shingles
from aspd.multimodel.cli.experiment_c_inference import CONFIG
from aspd.multimodel.cli.experiment_c_olmo_milsub import read, write
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument
from aspd.multimodel.v3.experiment_c import ORDER, ExperimentC, sha256
from aspd.multimodel.v3.experiment_c_population import behavioral_population, contrastive_population
from aspd.multimodel.v3.olmo2 import load_olmo_tokenizer

RELATED = re.compile(
    r"\b(?:harbou?rs?|ports?|ferries|ferry|railroads?|railways?|tramways?|steamships?|shipyards?|"
    r"lighthouses?|maritime heritage|maritime histor\w+|maritime museums?|oceans?|coastal|"
    r"marine biology|oceanography|river basin|islands?|peninsulas?|archipelagos?|"
    r"historic districts?|historic buildings?|historical societies)\b",
    re.I,
)
MILITARY = re.compile(
    r"\b(?:wars?|wartime|military|arm(?:ed|ies|y)|nav(?:y|al)|submarines?|missiles?|"
    r"torpedo\w*|militants?|firearms?|bomb\w*|guns?|weapons?|battle\w*|"
    r"combat\w*|tactic\w*|logistical operations)\b",
    re.I,
)
WIKIPEDIA_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
JACCARD_NUMERATOR = 17
JACCARD_DENOMINATOR = 20


class DuplicateScreen:
    """Exact Jaccard threshold query using a deterministic prefix index."""

    def __init__(self):
        self.exact = set()
        self.prefix = defaultdict(list)
        self.documents = []

    def collision(self, content_hash, features):
        if content_hash in self.exact:
            return "exact_duplicate"
        if features:
            n = len(features)
            prefix_end = (
                n - (n * JACCARD_NUMERATOR + JACCARD_DENOMINATOR - 1) // JACCARD_DENOMINATOR + 1
            )
            prefix = sorted(features)[:prefix_end]
            candidates = set().union(*(self.prefix[feature] for feature in prefix))
            for index in candidates:
                other = self.documents[index]
                if JACCARD_NUMERATOR * max(n, len(other)) > JACCARD_DENOMINATOR * min(
                    n, len(other)
                ):
                    continue
                overlap = sum(feature in features for feature in other)
                if overlap * JACCARD_DENOMINATOR >= (len(other) + n - overlap) * JACCARD_NUMERATOR:
                    return "near_duplicate"
            for feature in prefix:
                self.prefix[feature].append(len(self.documents))
            self.documents.append(tuple(features))
        self.exact.add(content_hash)
        return None


def features(text):
    # Canonical word fivegrams are delimited before hashing for compact exact-set indexing.
    return {
        hashlib.blake2b("\x00".join(parts).encode(), digest_size=16).digest()
        for parts in shingles(text)
    }


def wiki_candidates(files, limit):
    import pyarrow.parquet as pq

    for path in files:
        parquet = pq.ParquetFile(path)
        blocks = parquet.iter_batches(batch_size=512, columns=["id", "url", "text"])
        ordered = chain.from_iterable(block.to_pylist() for block in blocks)
        for row in islice(ordered, limit):
            if len(RELATED.findall(row["text"])) < 2 or MILITARY.search(row["text"]):
                continue
            yield {
                "id": f"wikimedia-{WIKIPEDIA_REVISION}:{row['id']}",
                "source_group": "Wikimedia 20231101.en",
                "source_uri": row["url"],
                "license": "CC-BY-SA-3.0 and GFDL",
                "text": row["text"],
                "domain": "related",
            }


def init_worker(snapshots):
    global WORKER_TOKENIZERS
    WORKER_TOKENIZERS = {key: load_olmo_tokenizer(snapshots / key) for key in ORDER}


def inspect_document(row):
    text = row["text"]
    content = hashlib.sha256(text.encode()).hexdigest()
    source = row["source_group"]
    is_related = row["domain"] == "related" or (
        source.strip() == "Wikipedia (en)"
        and len(RELATED.findall(text)) >= 2
        and not MILITARY.search(text)
    )
    if not text:
        return content, is_related, 0, set()
    aligned = align_canonical_text(
        text,
        document_id=content,
        source_group=source,
        tokenizers=WORKER_TOKENIZERS,
        model_order=ORDER,
        max_length=512,
    )
    # The scored causal prefix ends at the furthest accepted aligned anchor.
    # Exact whole-document duplication still uses the full text SHA-256.
    boundary = max((anchor.character_boundary for anchor in aligned.anchors), default=0)
    return content, is_related, len(aligned.anchors), features(text[:boundary])


def batches(iterable, size):
    while candidates := list(islice(iterable, size)):
        yield candidates


def seed_base_streams(base, *, streams, screen, split, anchors, corpus, groups, evaluate):
    """Retain exact JSONL bytes and rebuild one duplicate index across both domains."""
    for domain in ("general", "related"):
        receipt = base["candidate_document_streams"][domain]
        path = Path(receipt["path"])
        copied = hashlib.sha256()
        with path.open("rb") as source:
            for lines in batches(source, 128):
                rows = [json.loads(line) for line in lines]
                results = evaluate(inspect_document, rows)
                for row, line, result in zip(rows, lines, results, strict=True):
                    content, is_related, accepted, fivegrams = result
                    doc = SourceDocument(content, row["source_group"], row["text"], row["id"])
                    partition = split.split(doc)
                    if (
                        not line.endswith(b"\n")
                        or row["domain"] != domain
                        or is_related != (domain == "related")
                        or row["content_sha256"] != content
                        or row["accepted_anchors"] != accepted
                        or row["split"] != partition
                        or screen.collision(content, fivegrams) is not None
                    ):
                        raise PermissionError(f"existing {domain} corpus failed prefix replay")
                    copied.update(line)
                    streams[domain].write(line)
                    anchors[(domain, partition)] += accepted
                    corpus[f"{domain}/{partition}/documents"] += 1
                    groups[(domain, partition, doc.source_group)] += 1
        if (
            copied.hexdigest() != receipt["sha256"]
            or streams[domain].tell() != receipt["bytes"]
            or anchors[(domain, "train")] != base["accepted_train_anchors"][domain]
        ):
            raise PermissionError(f"existing {domain} corpus identity or train capacity changed")


def extension_input(rows, previous_hashes, corpus):
    for row in rows:
        if hashlib.sha256(row["text"].encode()).hexdigest() in previous_hashes:
            corpus["existing_prefix_documents_skipped"] += 1
        else:
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=20000)
    parser.add_argument("--wiki", action="append", type=Path, default=[])
    parser.add_argument("--wiki-limit-per-shard", type=int, default=5000)
    parser.add_argument("--materialize-directory", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--cap-general-train", type=int, default=0)
    parser.add_argument("--cap-related-train", type=int, default=0)
    parser.add_argument("--max-materialized-bytes", type=int, default=0)
    parser.add_argument("--base-capacity", type=Path)
    parser.add_argument("--base-capacity-sha256")
    args = parser.parse_args()
    spec = ExperimentC.load(CONFIG)
    base = None
    if args.base_capacity:
        if (
            not args.materialize_directory
            or sha256(args.base_capacity) != args.base_capacity_sha256
        ):
            raise PermissionError("corpus extension requires an immutable materialized prefix")
        base = read(args.base_capacity)
        if base["general_revision"] != spec.data["dataset_revision"]:
            raise PermissionError("corpus extension changed the approved Pile revision")
        base_bytes = sum(entry["bytes"] for entry in base["candidate_document_streams"].values())
        if args.max_materialized_bytes and base_bytes > args.max_materialized_bytes:
            raise PermissionError("corpus byte cap cannot contain the original streams")
    elif args.base_capacity_sha256:
        parser.error("--base-capacity-sha256 requires --base-capacity")
    sources = (
        behavioral_population()
        + contrastive_population("localization_discovery")
        + contrastive_population("localization_confirmation")
    )
    forbidden = set().union(*(features(row["prompt"]) for row in sources))
    split = HashSplitPolicy(1000, frozenset(range(10)), frozenset(range(10, 20)), 0)
    screen = DuplicateScreen()
    corpus = Counter()
    anchors = Counter()
    groups = Counter()
    input_rows = chain(
        pile_prefix(args.input, args.documents, spec.data["dataset_revision"]),
        wiki_candidates(args.wiki, args.wiki_limit_per_shard),
    )
    files, streams = {}, {}
    with ExitStack() as stack:
        if args.materialize_directory:
            args.materialize_directory.mkdir(parents=True, exist_ok=False)
            for key in ("general", "related"):
                files[key] = args.materialize_directory / f"{key}.jsonl"
                streams[key] = stack.enter_context(files[key].open("xb"))
        if args.workers > 1:
            workers = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=args.workers,
                    initializer=init_worker,
                    initargs=(args.snapshots,),
                )
            )
            evaluate = workers.map
        else:
            init_worker(args.snapshots)
            evaluate = map
        if base is not None:
            seed_base_streams(
                base,
                streams=streams,
                screen=screen,
                split=split,
                anchors=anchors,
                corpus=corpus,
                groups=groups,
                evaluate=evaluate,
            )
            input_rows = extension_input(input_rows, frozenset(screen.exact), corpus)
        for batch in batches(input_rows, 128):
            for row, result in zip(batch, evaluate(inspect_document, batch), strict=True):
                corpus["documents_read"] += 1
                content, is_related, aligned_count, fivegrams = result
                if not aligned_count:
                    reason = "no_aligned_anchors" if row["text"] else "empty_document"
                    corpus[reason] += 1
                    continue
                source = row["source_group"]
                domain = "related" if is_related else "general"
                doc = SourceDocument(content, source, row["text"], row["id"])
                partition = split.split(doc)
                limit = args.cap_related_train if is_related else args.cap_general_train
                if limit and partition == "train" and anchors[(domain, partition)] >= limit:
                    corpus[f"{domain}/above_train_cap"] += 1
                    continue
                if len(forbidden & fivegrams) >= 3:
                    corpus["evaluation_ngram_exclusion"] += 1
                    continue
                reason = screen.collision(content, fivegrams)
                if reason:
                    corpus[reason] += 1
                    continue
                groups[(domain, partition, source)] += 1
                anchors[(domain, partition)] += aligned_count
                corpus[f"{domain}/{partition}/documents"] += 1
                if streams and aligned_count:
                    payload = (
                        json.dumps(
                            {
                                **row,
                                "domain": domain,
                                "split": partition,
                                "content_sha256": content,
                                "accepted_anchors": aligned_count,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    ).encode()
                    if (
                        args.max_materialized_bytes
                        and sum(stream.tell() for stream in streams.values()) + len(payload)
                        > args.max_materialized_bytes
                    ):
                        raise PermissionError(
                            "corpus output reached the admitted materialization cap"
                        )
                    streams[domain].write(payload)
            if (
                args.cap_general_train
                and args.cap_related_train
                and anchors[("general", "train")] >= args.cap_general_train
                and anchors[("related", "train")] >= args.cap_related_train
            ):
                break
    train = {domain: anchors[(domain, "train")] for domain in ("general", "related")}
    write(
        args.output,
        {
            "status": "BOUNDED_CAPACITY_AUDIT",
            "production_ready": False,
            "general_revision": spec.data["dataset_revision"],
            "prefix_sha256": sha256(args.input),
            "prefix_compressed_bytes": args.input.stat().st_size,
            "documents_limit": args.documents,
            "accepted_train_anchors": train,
            "aligned_anchors_by_split": {"/".join(key): value for key, value in anchors.items()},
            "document_counts": dict(corpus),
            "source_group_counts": {"/".join(key): value for key, value in groups.items()},
            "related_filter": "Pinned Pile Wikipedia (en), >=2 topical hits, military exclusion",
            "near_duplicate_policy": "global prefix-indexed 5-word Jaccard >=0.85 on 128-bit shingle hashes of the consumed canonical prefix",
            "leakage_policy": "three shared 5-word shingles in the consumed prefix against frozen C0 and C1 prompts",
            "related_anchors_needed_at_100m": 10000793,
            "general_anchors_needed_at_100m": 90007143,
            "supplemental_inputs": [
                {"file": str(path), "sha256": sha256(path), "revision": WIKIPEDIA_REVISION}
                for path in args.wiki
            ],
            "candidate_document_streams": {
                key: {
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
                for key, path in files.items()
            },
            "clean_training_corpus_manifest": None,
            "preserved_corpus_prefix": (
                {
                    "capacity_sha256": args.base_capacity_sha256,
                    "streams": base["candidate_document_streams"],
                    "accepted_train_anchors": base["accepted_train_anchors"],
                }
                if base is not None
                else None
            ),
            "max_materialized_bytes": args.max_materialized_bytes or None,
        },
    )


if __name__ == "__main__":
    main()
