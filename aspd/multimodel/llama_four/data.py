"""Bounded document store with an exact, deterministic mixed anchor cursor."""

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from aspd.multimodel.v3.llama_four import ORDER, align_llama_document
from aspd.multimodel.v3.production_stream import ModelPoolInputs

from .settings import DOMAINS, atomic_json, digest, fingerprint

SPLITS = ("train", "calibration", "validation")
CORPUS_SCHEMA = 3
EXCLUSION_POLICY = "nfkc_casefold_whitespace_literal_substring_v2"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def corpus_split(uid):
    bucket = int(uid[:16], 16) % 100
    return "validation" if bucket < 2 else "calibration" if bucket < 4 else "train"


def validated_document(row):
    if not isinstance(row, dict):
        raise ValueError("Each document must be a JSON object")

    def field(key):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip() or any(ord(ch) < 32 for ch in value):
            raise ValueError(f"{key} must be a nonempty provenance string")
        return value.strip()

    text = row.get("text")
    if not isinstance(text, str) or not normalize(text) or "\x00" in text:
        raise ValueError("text must be valid nonempty Unicode without NUL")
    try:
        text.encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("text must be valid Unicode") from exc
    source, revision, license_id, domain = (
        field(key) for key in ("source", "revision", "license", "domain")
    )
    if domain not in DOMAINS:
        raise ValueError("Unknown source domain")
    normalized = normalize(text)
    text_id = fingerprint(normalized)
    if "parent_document_id" in row or "segment_id" in row:
        parent_id = field("parent_document_id")
        segment = field("segment_id")
        parent = fingerprint(["parent", source, parent_id])
        uid = fingerprint(["segment", parent, segment])
    else:
        parent, segment, uid = text_id, None, text_id
    return text, normalized, text_id, (source, revision, license_id), domain, parent, segment, uid


def build_store(raw, output, tokenizers, settings, exclusion, *, max_database_bytes=None):
    output = Path(output)
    manifest = output.with_suffix(".json")
    staging = output.with_suffix(".incomplete")
    if output.exists() or staging.exists() or manifest.exists():
        raise FileExistsError("Use a new immutable prepared corpus path")
    output.parent.mkdir(parents=True, exist_ok=True)
    if exclusion is None and not settings.synthetic:
        raise ValueError("Provide a nonempty JSON array of benchmark and held-out prompt strings")
    receipt, phrases = None, set()
    if exclusion is not None:
        payload = Path(exclusion).read_bytes()
        supplied = json.loads(payload)
        if (
            not isinstance(supplied, list)
            or not supplied
            or any(not isinstance(value, str) or not normalize(value) for value in supplied)
        ):
            raise ValueError("Exclusions must be a nonempty JSON array of nonempty strings")
        phrases = {normalize(value) for value in supplied}
        receipt = hashlib.sha256(payload).hexdigest()
    # Match complete normalized literals anywhere, including immediately after quotation marks.
    restrictions = re.compile("|".join(map(re.escape, sorted(phrases)))) if phrases else None
    dropped, counts, sources = Counter(), Counter(), set()
    demographics = defaultdict(Counter)
    domain_rejects = defaultdict(Counter)
    length_counts = defaultdict(Counter)
    with closing(sqlite3.connect(staging)) as store, store, Path(raw).open() as stream:
        if max_database_bytes is not None:
            if max_database_bytes < 2**20:
                raise ValueError("Corpus write budget must be at least 1 MiB")
            page_size = store.execute("PRAGMA page_size").fetchone()[0]
            store.execute(f"PRAGMA max_page_count={max_database_bytes // page_size}")
        store.executescript("""
            CREATE TABLE docs (
                uid TEXT PRIMARY KEY, parent TEXT NOT NULL, split TEXT NOT NULL, domain TEXT NOT NULL,
                ordinal INTEGER NOT NULL, count INTEGER NOT NULL, payload TEXT NOT NULL
            );
            CREATE UNIQUE INDEX stream_order ON docs(split, domain, ordinal);
            CREATE TABLE seen(uid TEXT PRIMARY KEY);
            CREATE TABLE parents(uid TEXT PRIMARY KEY, origin TEXT NOT NULL);
            CREATE TABLE segments(uid TEXT PRIMARY KEY, text_sha TEXT NOT NULL);
            CREATE TABLE excluded_parents(uid TEXT PRIMARY KEY);
        """)
        if restrictions is not None:
            # An excluded segment excludes its whole source document, even if earlier
            # siblings did not contain the restricted text.
            for line in stream:
                row = json.loads(line)
                if "parent_document_id" in row or "segment_id" in row:
                    _, normalized, _, _, _, parent, _, _ = validated_document(row)
                    if restrictions.search(normalized):
                        store.execute(
                            "INSERT OR IGNORE INTO excluded_parents VALUES (?)", (parent,)
                        )
            stream.seek(0)
        ordinals = Counter()
        for line in stream:
            row = json.loads(line)
            text, normalized, text_id, source, domain, parent, segment, uid = validated_document(
                row
            )
            split = corpus_split(parent)
            audited = demographics[domain]
            audited["input_segments"] += 1
            if segment is not None:
                origin = json.dumps([*source, domain])
                store.execute("INSERT OR IGNORE INTO parents VALUES (?, ?)", (parent, origin))
                if store.execute(
                    "SELECT origin FROM parents WHERE uid=?", (parent,)
                ).fetchone() != (origin,):
                    raise ValueError("Conflicting provenance or domain for a parent document")
                store.execute("INSERT OR IGNORE INTO segments VALUES (?, ?)", (uid, text_id))
                if store.execute(
                    "SELECT text_sha FROM segments WHERE uid=?", (uid,)
                ).fetchone() != (text_id,):
                    raise ValueError("A parent/segment identity refers to different text")
            if restrictions is not None and restrictions.search(normalized):
                dropped["excluded_text"] += 1
                domain_rejects[domain]["excluded_text"] += 1
                continue
            if (
                segment is not None
                and store.execute(
                    "SELECT 1 FROM excluded_parents WHERE uid=?", (parent,)
                ).fetchone()
            ):
                dropped["excluded_parent"] += 1
                domain_rejects[domain]["excluded_parent"] += 1
                continue
            if not store.execute("INSERT OR IGNORE INTO seen VALUES (?)", (text_id,)).rowcount:
                dropped["duplicate_document"] += 1
                domain_rejects[domain]["duplicate_document"] += 1
                continue
            if settings.synthetic:
                ids = tuple(
                    3 + int(fingerprint(word)[:8], 16) % 38
                    for word in re.findall(r"\S+", text)[: settings.sequence_length]
                )
                positions = {key: list(range(len(ids))) for key in ORDER}
                tokens = {key: ids for key in ORDER}
                anchors = [fingerprint([uid, index]) for index in range(len(ids))]
                audited["candidate_canonical_boundaries"] += len(ids)
            else:
                aligned = align_llama_document(
                    text, uid, row["domain"], tokenizers, settings.sequence_length
                )
                positions = {
                    key: [anchor.positions[key].token_index for anchor in aligned.anchors]
                    for key in ORDER
                }
                tokens = {key: doc.input_ids for key, doc in aligned.tokenized.items()}
                anchors = [anchor.anchor_id for anchor in aligned.anchors]
                dropped.update(aligned.rejection_counts)
                domain_rejects[domain].update(aligned.rejection_counts)
                audited["candidate_canonical_boundaries"] += len(
                    set().union(*(doc.boundary_to_token for doc in aligned.tokenized.values()))
                )
            if not anchors:
                dropped["no_aligned_anchor"] += 1
                domain_rejects[domain]["no_aligned_anchor"] += 1
                continue
            for key in ORDER:
                tokens[key] = tokens[key][: max(positions[key]) + 1]
            ordinal = ordinals[split, domain]
            ordinals[split, domain] += 1
            payload = json.dumps(
                {"tokens": tokens, "positions": positions, "anchors": anchors},
                separators=(",", ":"),
            )
            store.execute(
                "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)",
                (uid, parent, split, domain, ordinal, len(anchors), payload),
            )
            counts[split, domain] += len(anchors)
            audited["accepted_segments"] += 1
            audited["accepted_anchors"] += len(anchors)
            length_counts[domain][max(map(len, tokens.values()))] += 1
            sources.add(source)
        parents_by_domain = dict(
            store.execute("SELECT domain, COUNT(DISTINCT parent) FROM docs GROUP BY domain")
        )
        for temporary in ("seen", "parents", "segments", "excluded_parents"):
            store.execute(f"DROP TABLE {temporary}")
    staging.replace(output)
    atomic_json(
        manifest,
        {
            "schema": CORPUS_SCHEMA,
            "database_sha256": digest(output),
            "raw_sha256": digest(raw),
            "source_manifest_sha256": digest(settings.source_manifest),
            "exclusions_sha256": receipt,
            "exclusion_policy": EXCLUSION_POLICY,
            "split_policy": "namespaced_parent_or_normalized_document_v1",
            "exclusion_count": len(phrases),
            "sequence_length": settings.sequence_length,
            "synthetic": settings.synthetic,
            "sources": sorted(sources),
            "counts": {
                split: {domain: counts[split, domain] for domain in DOMAINS} for split in SPLITS
            },
            "rejections": dict(dropped),
            "excluded_parent_policy": "exclude_all_segments_if_any_segment_matches_literal",
            "qualification_by_domain": {
                domain: {
                    **demographics[domain],
                    "accepted_parent_documents": parents_by_domain.get(domain, 0),
                    "accepted_max_native_length_histogram": dict(length_counts[domain]),
                    "rejections": dict(domain_rejects[domain]),
                }
                for domain in DOMAINS
            },
        },
    )
    return manifest


def mixture_cycle(shares):
    remaining = list(shares)
    for slot in range(100):
        index = max(
            (i for i, value in enumerate(remaining) if value),
            key=lambda i: shares[i] * (slot + 1) - 100 * (shares[i] - remaining[i]),
        )
        remaining[index] -= 1
        yield DOMAINS[index]


def mixture_counts(cycle, anchors):
    cycles, tail = divmod(anchors, len(cycle))
    target = Counter(cycle[:tail])
    target.update({key: count * cycles for key, count in Counter(cycle).items()})
    return target


class Corpus:
    def __init__(self, path, settings, *, verify=True):
        path = Path(path).resolve()
        self.manifest_path = path.with_suffix(".json")
        self.manifest = json.loads(self.manifest_path.read_text())
        self.identity = digest(self.manifest_path)
        info = self.manifest
        if (
            info["schema"] != CORPUS_SCHEMA
            or info.get("exclusion_policy") != EXCLUSION_POLICY
            or info.get("split_policy") != "namespaced_parent_or_normalized_document_v1"
            or info["sequence_length"] != settings.sequence_length
            or info["synthetic"] != settings.synthetic
            or info["source_manifest_sha256"] != digest(settings.source_manifest)
            or (
                not settings.synthetic
                and (not info["exclusions_sha256"] or info.get("exclusion_count", 0) < 1)
            )
            or (verify and digest(path) != info["database_sha256"])
        ):
            raise ValueError("Dataset/schema/source identity does not match configuration")
        self.store = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        self.cycle = tuple(mixture_cycle(settings.shares))

    def capacity(self, split, count):
        for domain, needed in mixture_counts(self.cycle, count).items():
            if needed > self.manifest["counts"][split][domain]:
                raise ValueError(f"{split}/{domain} requires {needed} verified anchors")

    def reader(self, split, cursor=None):
        return Reader(self, split, cursor)

    def close(self):
        self.store.close()


class Reader:
    def __init__(self, corpus, split, cursor):
        if split not in SPLITS:
            raise ValueError("Unknown corpus split")
        self.corpus, self.split = corpus, split
        self.exposures = 0
        self.positions = {key: [0, 0] for key in DOMAINS}
        if cursor is not None:
            self._restore(cursor)
        self.pending = {}

    def _restore(self, cursor):
        if not isinstance(cursor, dict):
            raise ValueError("Invalid aligned-anchor cursor")
        exposures = cursor.get("exposures")
        positions = cursor.get("positions")
        if type(exposures) is not int or exposures < 0 or not isinstance(positions, dict):
            raise ValueError("Invalid aligned-anchor cursor")
        if set(positions) != set(DOMAINS):
            raise ValueError("Aligned-anchor cursor domain inventory differs")
        consumed = mixture_counts(self.corpus.cycle, exposures)
        for domain, position in positions.items():
            if (
                not isinstance(position, list | tuple)
                or len(position) != 2
                or any(type(n) is not int or n < 0 for n in position)
            ):
                raise ValueError(f"Invalid aligned-anchor cursor position in {domain}")
            ordinal, offset = position
            docs, earlier = self.corpus.store.execute(
                "SELECT COUNT(*), COALESCE(SUM(count),0) FROM docs "
                "WHERE split=? AND domain=? AND ordinal<?",
                (self.split, domain, ordinal),
            ).fetchone()
            current = self.corpus.store.execute(
                "SELECT count FROM docs WHERE split=? AND domain=? AND ordinal=?",
                (self.split, domain, ordinal),
            ).fetchone()
            if (
                docs != ordinal
                or earlier + offset != consumed[domain]
                or (offset != 0 if current is None else offset >= current[0])
            ):
                raise ValueError(f"Aligned-anchor cursor does not match exposure count in {domain}")
        self.exposures = exposures
        self.positions = {domain: list(value) for domain, value in positions.items()}

    def state(self):
        return {
            "exposures": self.exposures,
            "positions": {k: v.copy() for k, v in self.positions.items()},
        }

    def pool(self, count):
        docs, placement, anchor_ids = {}, [], []
        for _ in range(count):
            domain = self.corpus.cycle[self.exposures % len(self.corpus.cycle)]
            ordinal, offset = self.positions[domain]
            if domain not in self.pending:
                record = self.corpus.store.execute(
                    "SELECT uid, count, payload FROM docs WHERE split=? AND domain=? AND ordinal=?",
                    (self.split, domain, ordinal),
                ).fetchone()
                if record is None:
                    raise ValueError(f"Exhausted aligned anchors in {self.split}/{domain}")
                uid, anchors, payload = record
                self.pending[domain] = uid, anchors, json.loads(payload)
            uid, anchors, document = self.pending[domain]
            if uid not in docs:
                docs[uid] = len(docs), document
            placement.append((uid, offset))
            anchor_ids.append(document["anchors"][offset])
            self.positions[domain] = [ordinal, offset + 1]
            if offset + 1 == anchors:
                self.positions[domain] = [ordinal + 1, 0]
                del self.pending[domain]
            self.exposures += 1
        if len(set(anchor_ids)) != count:
            raise ValueError("Repeated canonical anchor within aligned pool")
        models = {}
        gather_rows = tuple(docs[uid][0] for uid, _ in placement)
        for key in ORDER:
            tokens = tuple(tuple(doc["tokens"][key]) for _, doc in docs.values())
            models[key] = ModelPoolInputs(
                tokens,
                tuple((1,) * len(ids) for ids in tokens),
                gather_rows,
                tuple(docs[uid][1]["positions"][key][offset] for uid, offset in placement),
            )
        return models, fingerprint(anchor_ids)


def write_example(path):
    with Path(path).open("x") as stream:
        for i in range(256):
            stream.write(
                json.dumps(
                    {
                        "text": f"Sample {i} contains stars and rivers near label {fingerprint(i)[:8]}.",
                        "domain": "general",
                        "source": "release synthetic smoke fixture",
                        "revision": "1",
                        "license": "CC0-1.0",
                    }
                )
                + "\n"
            )
