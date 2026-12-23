"""Expand the original streamed WikiText corpus while copying its JSONL prefix byte for byte."""

import argparse
import json
import re
import shutil
from pathlib import Path

from aspd.multimodel.llama_four.data import normalize
from aspd.multimodel.llama_four.settings import atomic_json, digest
from scripts.prepare_pair_wikitext import REVISION, SHARD_SHA256, SOURCE, TITLE

SECOND_SHA256 = "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"
SECOND_SOURCE = SOURCE.replace("train-00000", "train-00001")
LICENSE = "CC-BY-SA-3.0 or GFDL (upstream WikiText license)"


def source_lines(shards):
    from pyarrow.parquet import ParquetFile

    for shard, source in zip(shards, (SOURCE, SECOND_SOURCE), strict=True):
        for batch in ParquetFile(shard).iter_batches(batch_size=4096, columns=["text"]):
            for line in batch.column(0).to_pylist():
                yield source, line


def articles(lines):
    origin, title, body = None, None, []
    for source, row in lines:
        if not row:
            continue
        line = row.strip()
        heading = TITLE.fullmatch(line)
        if heading:
            if title is not None and body:
                yield origin, title, "\n".join(body)
            origin, title, body = source, heading[1].strip(), []
        elif title is not None and line:
            body.append(line)
    if title is not None and body:
        yield origin, title, "\n".join(body)


def extend(shards, original, manifest, exclusions, output):
    if [digest(path) for path in shards] != [SHARD_SHA256, SECOND_SHA256]:
        raise ValueError("WikiText snapshot shard hash mismatch")
    prior = json.loads(manifest.read_text())
    if digest(original) != prior["raw_sha256"] or digest(exclusions) != prior["exclusions_sha256"]:
        raise ValueError("Original corpus prefix or exclusions differ from its frozen manifest")
    reserved = json.loads(exclusions.read_text())
    if not reserved or any(
        not isinstance(value, str) or not normalize(value) for value in reserved
    ):
        raise ValueError("A nonempty sealed exclusion set is required")
    literals = re.compile("|".join(map(re.escape, sorted({normalize(v) for v in reserved}))))
    with original.open(encoding="utf-8") as stream:
        seen = {json.loads(line)["parent_document_id"] for line in stream}
    stats = {
        "prefix_parents": len(seen),
        "appended_parents": 0,
        "appended_words": 0,
        "appended_segments": 0,
        "excluded_parents": 0,
    }
    staging = output.with_suffix(".partial")
    if output.exists():
        raise FileExistsError(output)
    with staging.open("xb") as stream, original.open("rb") as prefix:
        shutil.copyfileobj(prefix, stream)
        for origin, title, body in articles(source_lines(shards)):
            parent = f"enwiki:{normalize(title)}"
            if parent in seen:
                continue
            if literals.search(normalize(f"{title} {body}")):
                stats["excluded_parents"] += 1
                continue
            tokens = body.split()
            if len(tokens) < 32:
                continue
            seen.add(parent)
            stats["appended_parents"] += 1
            for start in range(0, len(tokens), 350):
                passage = tokens[start : start + 350]
                if len(passage) < 16:
                    break
                record = {
                    "source": origin,
                    "revision": REVISION,
                    "license": LICENSE,
                    "domain": "general",
                    "parent_document_id": parent,
                    "segment_id": f"words-{start:09d}",
                    "text": " ".join(passage),
                }
                stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                stats["appended_words"] += len(passage)
                stats["appended_segments"] += 1
    staging.rename(output)
    atomic_json(
        output.with_suffix(".json"),
        {
            **stats,
            "source_revision": REVISION,
            "shard_sha256": dict(
                zip((SOURCE, SECOND_SOURCE), (SHARD_SHA256, SECOND_SHA256), strict=True)
            ),
            "original_sha256": prior["raw_sha256"],
            "expanded_sha256": digest(output),
            "exclusions_sha256": prior["exclusions_sha256"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "second", "original", "manifest", "exclusions", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    extend((args.first, args.second), args.original, args.manifest, args.exclusions, args.output)


if __name__ == "__main__":
    main()
