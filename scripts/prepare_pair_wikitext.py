"""Extract article-grouped, nonoverlapping WikiText passages for Base–Finance ASPD."""

import argparse
import json
import re
from pathlib import Path

from aspd.multimodel.llama_four.data import normalize
from aspd.multimodel.llama_four.settings import digest

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SOURCE = "Salesforce/wikitext:wikitext-103-raw-v1/train-00000-of-00002.parquet"
SHARD_SHA256 = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
TITLE = re.compile(r"= ([^=]+) =")


def articles(lines):
    title, body = None, []
    for record in lines:
        if not record:
            continue
        line = record.strip()
        heading = TITLE.fullmatch(line)
        if heading:
            if title is not None and body:
                yield title, "\n".join(body)
            title, body = heading[1].strip(), []
        elif title is not None and line:
            body.append(line)
    if title is not None and body:
        yield title, "\n".join(body)


def extract(lines, output, exclusions, limit):
    restrictions = re.compile("|".join(re.escape(item) for item in sorted(exclusions)))
    parents = {}
    words = segments = excluded = 0
    for title, body in articles(lines):
        identity = normalize(title)
        if identity in parents:
            continue
        if restrictions.search(normalize(f"{title} {body}")):
            excluded += 1
            continue
        tokens = body.split()
        if len(tokens) < 32:
            continue
        parents[identity] = title
        for start in range(0, len(tokens), 350):
            passage = tokens[start : start + 350]
            if len(passage) < 16:
                break
            row = {
                "domain": "general",
                "source": SOURCE,
                "revision": REVISION,
                "license": "CC-BY-SA-3.0 or GFDL (upstream WikiText license)",
                "parent_document_id": f"enwiki:{identity}",
                "segment_id": f"words-{start:09d}",
                "text": " ".join(passage),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            words += len(passage)
            segments += 1
        if words >= limit:
            break
    return {"words": words, "parents": len(parents), "segments": segments, "excluded": excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "exclusions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--word-limit", type=int, default=16_000_000)
    args = parser.parse_args()
    if args.word_limit <= 0 or digest(args.parquet) != SHARD_SHA256:
        raise ValueError("Expected the pinned WikiText shard and a positive word budget")
    exclusions = json.loads(args.exclusions.read_text())
    if not exclusions or any(
        not isinstance(value, str) or not normalize(value) for value in exclusions
    ):
        raise ValueError("Expected a nonempty set of reserved evaluation literals")
    from pyarrow.parquet import ParquetFile

    parquet = ParquetFile(args.parquet)
    lines = (
        line
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"])
        for line in batch.column(0).to_pylist()
    )
    staging = args.output.with_suffix(".staging")
    with staging.open("x", encoding="utf-8") as stream:
        result = extract(lines, stream, {normalize(value) for value in exclusions}, args.word_limit)
    if result["words"] < args.word_limit:
        raise ValueError(f"The pinned input exhausted the requested source budget: {result}")
    if args.output.exists():
        raise FileExistsError(args.output)
    staging.rename(args.output)
    print(
        json.dumps(
            {
                **result,
                "source": SOURCE,
                "revision": REVISION,
                "parquet_sha256": SHARD_SHA256,
                "input_sha256": digest(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
