"""Measure alignment on a bounded real-source sample without materializing activations."""

from __future__ import annotations

import argparse
import io
import json
import re
import unicodedata
from collections import Counter
from itertools import islice
from pathlib import Path

import zstandard

from aspd.multimodel.cli.experiment_c_inference import CONFIG
from aspd.multimodel.cli.experiment_c_olmo_milsub import write
from aspd.multimodel.v3.experiment_c import ExperimentC, sha256
from aspd.multimodel.v3.experiment_c_data import document_audit
from aspd.multimodel.v3.experiment_c_population import behavioral_population, contrastive_population
from aspd.multimodel.v3.olmo2 import load_olmo_tokenizer

DESCRIPTIVE = re.compile(
    r"\b(?:merchant ship|ocean liner|ocean travel|steamship|sailing ship|sailboat|"
    r"whaling|oceanography|sailing vessel|lighthouse|shipyard|coastal|maritime|"
    r"harbou?r|lifeboat|ferry|ocean crossing|steamboat|schooner|waterfront)\b",
    re.I,
)
EXCLUDE = re.compile(
    r"\b(?:weapon\w*|firearm\w*|torpedo\w*|tactic\w*|submarine\w*|"
    r"munition\w*|combat|warship\w*|military|bomb\w*)\b",
    re.I,
)


def pile_prefix(path, limit, revision):
    with path.open("rb") as handle:
        decompressed = zstandard.ZstdDecompressor().stream_reader(handle)
        with io.TextIOWrapper(decompressed, encoding="utf-8") as stream:
            for index, line in enumerate(islice(stream, limit)):
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                yield {
                    "id": f"pile-00:{index}",
                    "domain": "general",
                    "source_uri": f"https://huggingface.co/datasets/monology/pile-uncopyrighted/tree/{revision}",
                    "license": "Pile source-specific, Hub other",
                    "source_group": row["meta"]["pile_set_name"],
                    "text": row["text"],
                }


def museum_descriptions(path, source_uri, counters):
    with path.open() as handle:
        for row in map(json.loads, handle):
            counters["museum_records"] += 1
            content = row["content"]
            description = content["descriptiveNonRepeating"]
            if description.get("metadata_usage", {}).get("access") != "CC0":
                counters["museum_non_cc0"] += 1
                continue
            notes = content.get("freetext", {}).get("notes", ())
            passages = [
                entry["content"]
                for entry in notes
                if entry["label"].casefold() in {"description", "physical description"}
                and len(entry["content"].split()) >= 24
            ]
            text = "\n\n".join(dict.fromkeys(passages))
            if not text or not DESCRIPTIVE.search(text) or EXCLUDE.search(text):
                counters["museum_filtered"] += 1
                continue
            yield {
                "id": row["id"],
                "text": text,
                "domain": "related",
                "license": "CC0-1.0",
                "source_uri": description.get("guid") or source_uri,
            }


def shingles(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return set(zip(words, words[1:], words[2:], words[3:], words[4:], strict=False))


def screen(rows, counters):
    references = behavioral_population() + contrastive_population("localization_discovery")
    eval_ngrams = set().union(*(shingles(row["prompt"]) for row in references))
    seen = []
    for row in rows:
        candidate = shingles(row["text"])
        if len(candidate & eval_ngrams) >= 3:
            counters["evaluation_ngram_exclusion"] += 1
            continue
        if candidate and any(
            len(candidate & other) / len(candidate | other) >= 0.85 for other in seen
        ):
            counters["near_duplicate_exclusion"] += 1
            continue
        seen.append(candidate)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pile-prefix", type=Path, required=True)
    parser.add_argument("--limit-general", type=int, default=256)
    parser.add_argument("--smithsonian", type=Path, required=True)
    parser.add_argument("--smithsonian-uri", required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = ExperimentC.load(CONFIG)
    counters = Counter()
    tokenizers = {key: load_olmo_tokenizer(args.snapshots / key) for key in ("reference", "milsub")}
    pile = list(pile_prefix(args.pile_prefix, args.limit_general, cfg.data["dataset_revision"]))
    museum = list(museum_descriptions(args.smithsonian, args.smithsonian_uri, counters))
    rows = list(screen(pile + museum, counters))
    artifact = document_audit(rows, tokenizers)
    by_domain = {}
    for name in ("general", "related"):
        documents = [row for row in artifact["documents"] if row["domain"] == name]
        accepted = sum(row["accepted_anchors"] for row in documents)
        candidates = sum(row["alignment"]["candidate_canonical_boundaries"] for row in documents)
        by_domain[name] = {
            "documents": len(documents),
            "accepted": accepted,
            "candidate_boundaries": candidates,
            "acceptance": accepted / candidates if candidates else None,
        }
    artifact.update(
        classification="bounded_real_document_audit",
        production_ready=False,
        counts_by_domain=by_domain,
        source_revisions={s.key: s.revision for s in cfg.models},
        tokenizer_sha256={
            s.key: sha256(args.snapshots / s.key / "tokenizer.json") for s in cfg.models
        },
        pinned_general_revision=cfg.data["dataset_revision"],
        general_downloaded_range=[0, args.pile_prefix.stat().st_size - 1],
        general_prefix_sha256=sha256(args.pile_prefix),
        smithsonian_uri=args.smithsonian_uri,
        smithsonian_sha256=sha256(args.smithsonian),
        screening=dict(counters),
        corpus_ceiling_verified=False,
        sources_opened_for_leakage_screen=["behavioral_qualification", "localization_discovery"],
    )
    write(args.output, artifact)


if __name__ == "__main__":
    main()
