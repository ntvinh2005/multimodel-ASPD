"""Collect versioned, permissively licensed, descriptive medical articles from PMC AWS."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256

BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
INVENTORY = "inventory-reports/pmc-oa-opendata/metadata/2026-12-10T01-00Z/manifest.json"
LICENSES = {"CC BY", "CC0"}
ARTICLE_TYPES = {"review-article", "systematic-review", "guideline"}
ARTICLE_LANGUAGE = "{http://www.w3.org/XML/1998/namespace}lang"
CASE = re.compile(
    r"\b(?:case (?:reports?|presentations?|series)|a \d{1,3}[- ]year[- ]old|"
    r"(?:our|the|a) patient (?:presented|was admitted|reported|named)|"
    r"medical record (?:number|no)|patient (?:identifier|initials)|"
    r"individually identifiable)\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    re.I,
)
MEDICAL = re.compile(r"\b(?:clinical|diagnosis|disease|patient|therapy|treatment|health|medicine)\b", re.I)


def md5(payload):
    return hashlib.md5(payload, usedforsecurity=False).hexdigest()


def fetch(key, expected):
    for attempt in range(3):
        try:
            with urlopen(BUCKET + key, timeout=18) as response:
                data = response.read()
            return data if md5(data) == expected else None
        except HTTPError as exc:
            if exc.code in (403, 404):
                return None
            if attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)
    raise RuntimeError("unreachable download retry")


def extract(data):
    root = ET.fromstring(data)
    if root.tag != "article" or root.get("article-type") not in ARTICLE_TYPES:
        return None
    if root.get(ARTICLE_LANGUAGE, "en") != "en":
        return None
    # Retain article prose only. Skip tables, figures, references, boxes,
    # affiliations, correspondence, and supplementary material.
    paragraphs = [*root.findall("./front/article-meta/abstract/p")]
    body = root.find("./body")
    todo = [body] if body is not None else []
    while todo:
        container = todo.pop()
        paragraphs.extend(p for p in container if p.tag == "p")
        todo.extend(reversed([sec for sec in container if sec.tag == "sec"]))
    blocks = [" ".join(" ".join(p.itertext()).split()) for p in paragraphs
              if not p.findall(".//table-wrap") and not p.findall(".//fig")
              and not p.findall(".//boxed-text") and not p.findall(".//supplementary-material")]
    text = "\n\n".join(block for block in blocks if block)
    if len(text) < 1800 or CASE.search(text) or len(MEDICAL.findall(text)) < 5:
        return None
    return text


def article(job):
    key, etag = job
    payload = fetch(key, etag)
    if payload is None:
        return "metadata_stale_or_missing", None
    row = json.loads(payload)
    if (row["license_code"] not in LICENSES or not row["is_pmc_openaccess"]
            or row["is_retracted"] or row["is_manuscript"] or row["is_historical_ocr"]
            or not row.get("pmid") or CASE.search(row["title"] or "")):
        return "metadata_screen", None
    parsed = urlsplit(row.get("xml_url") or "")
    hashes = parse_qs(parsed.query).get("md5", [])
    if parsed.scheme != "s3" or parsed.netloc != "pmc-oa-opendata" or len(hashes) != 1:
        return "xml_unavailable", None
    xml = fetch(parsed.path.lstrip("/"), hashes[0])
    if xml is None:
        return "xml_stale_or_missing", None
    text = extract(xml)
    if text is None:
        return "article_screen", None
    return "accepted", {
        "id": f"{row['pmcid']}.{row['version']}", "pmcid": row["pmcid"], "pmid": str(row["pmid"]),
        "source_uri": BUCKET + parsed.path.lstrip("/"), "source_group": "PMC OA",
        "license": row["license_code"], "metadata_etag": etag,
        "xml_sha256": hashlib.sha256(xml).hexdigest(), "inventory": INVENTORY, "text": text,
    }


def inventory_rows(path):
    with gzip.open(path, "rt") as file:
        previous = None
        for bucket, key, _, etag in csv.reader(file):
            if bucket != "pmc-oa-opendata" or not re.fullmatch(r"metadata/PMC\d+\.\d+\.json", key):
                raise ValueError(f"Unexpected PMC inventory row: {key}")
            pmcid = key.split(".")[0]
            if previous and previous[0].split(".")[0] != pmcid:
                yield previous
                previous = None
            if previous is None or int(key.split(".")[1]) > int(previous[0].split(".")[1]):
                previous = (key, etag)
        if previous:
            yield previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "inventory-shard", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--skip-metadata", type=int, default=0)
    parser.add_argument("--limit-metadata", type=int, default=120_000)
    parser.add_argument("--limit-articles", type=int, default=3500)
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 25))
    args = parser.parse_args()
    row = json.loads(args.manifest.read_bytes())["files"][args.shard_index]
    if md5(args.inventory_shard.read_bytes()) != row["MD5checksum"]:
        raise ValueError("PMC inventory shard checksum mismatch")
    receipts = Counter()
    candidates = islice(inventory_rows(args.inventory_shard), args.skip_metadata,
                         args.skip_metadata + args.limit_metadata)
    with args.output.open("x") as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
        while receipts["accepted"] < args.limit_articles and (batch := list(islice(candidates, 128))):
            for status, doc in pool.map(article, batch):
                receipts[status] += 1
                if doc is not None:
                    output.write(json.dumps(doc, ensure_ascii=False) + "\n")
            output.flush()
            if len(receipts) and sum(receipts.values()) % 4096 == 0:
                print(dict(receipts), flush=True)
    write_json_immutable(args.output.with_suffix(".receipt.json"), {
        "source_inventory": INVENTORY, "inventory_manifest_sha256": sha256(args.manifest),
        "inventory_shard": row, "next_metadata_offset": args.skip_metadata + sum(receipts.values()),
        "counts": dict(receipts), "output_sha256": sha256(args.output),
    })


if __name__ == "__main__":
    main()
