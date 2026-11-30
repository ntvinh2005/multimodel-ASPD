"""Seal Experiment C's fresh relational discovery data and native alignments."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, sealed, verified
from aspd.multimodel.cli.cache_interval_background import cache_name
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.prepare_endpoint_binding import native_endpoints
from aspd.multimodel.cli.prepare_interval_extension import write_rows
from aspd.multimodel.cli.prepare_temporal import prepare_example
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3 import relational_composition as design


def audit(rows):
    counts = Counter()
    available = Counter()
    by_key = {
        (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r for r in rows
    }
    for domain in design.DESCRIPTIONS:
        reference = by_key[domain, "reference"]
        for condition in design.CONDITIONS:
            comparison = by_key[domain, condition]
            for model, endpoints in comparison["endpoints"].items():
                for role, other in endpoints.items():
                    available[f"{domain}/{condition}/{model}/{role}"] += 1
                    if role not in reference["endpoints"][model]:
                        continue
                    clean = reference["endpoints"][model][role]
                    key = f"{domain}/{condition}/{model}/{role}"
                    counts[key + "/n"] += 1
                    counts[key + "/same_token_count"] += len(clean["token_ids"]) == len(
                        other["token_ids"]
                    )
                    counts[key + "/same_token_ids"] += clean["token_ids"] == other["token_ids"]
                    counts[key + "/same_native_position"] += clean["position"] == other["position"]
    return counts, available


def prepare(args):
    config, reference = read_contract(args.config)
    if (
        config["experiment_id"] != design.DATASET
        or config["dataset"]["discovery_families"] != len(design.DISCOVERY_POOLS)
        or reference["checkpoint_manifest_sha256"] != CHECKPOINT
    ):
        raise ValueError("Unexpected Experiment C checkpoint or discovery contract")
    registry, tokenizers = load_tokenizer_contract(reference)
    prior = sealed(args.prior_discovery, "PREPARED")
    with verified(args.prior_discovery, prior, "discovery.jsonl").open() as stream:
        seen = {r["example"]["prompt"] for r in map(json.loads, stream)}
    cache = sealed(args.background, "COMPLETE")
    if cache["stage"] != "background-pools" or cache["checkpointSha256"] != CHECKPOINT:
        raise ValueError("Expected the existing aligned natural-background cache at step 61036")
    cap = config["dataset"]["max_sequence_tokens"]
    flat, pools = [], []
    contrasts, available, missing = Counter(), Counter(), Counter()
    for index, group in design.examples(config["seed"]):
        verified(args.background, cache, cache_name(index))
        rows = []
        for example in group:
            if example["prompt"] in seen:
                raise ValueError(f"Duplicate experimental prompt {example['example_id']}")
            seen.add(example["prompt"])
            row = prepare_example(example, tokenizers, cap, design.DATASET)
            missing_roles = {span["role"] for span in row["unavailable_spans"]}
            if missing_roles - {"relation_marker"}:
                raise ValueError(
                    f"Unaligned entity boundaries {example['example_id']}: {missing_roles}"
                )
            missing.update(missing_roles)
            native_row = dict(
                row,
                example=dict(
                    example,
                    spans=[span for span in example["spans"] if span["role"] not in missing_roles],
                ),
            )
            row["endpoints"] = native_endpoints(native_row, tokenizers, cap)
            rows.append(row)
        anchors = sum(len(row["alignment"]["anchors"]) for row in rows)
        if anchors > reference["batch_topk"]["task_anchor_budget_per_pool"]:
            raise ValueError(f"Pool {index} exceeds the fixed task anchor budget with {anchors}")
        observed, roles = audit(rows)
        contrasts.update(observed)
        available.update(roles)
        flat.extend(rows)
        pools.append(
            {
                "background": index,
                "examples": [r["example"]["example_id"] for r in rows],
                "task_anchors": anchors,
            }
        )
    args.output.mkdir(parents=True)
    write_rows(args.output / "discovery.jsonl", flat)
    write_json(args.output / "pools.json", pools)
    write_json(
        args.output / "tokenization-audit.json",
        {
            "contrasts": dict(contrasts),
            "available": dict(available),
            "unaligned_roles": dict(missing),
        },
    )
    write_json(
        args.output / "manifest.json",
        {
            "dataset": design.DATASET,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(args.config),
            "generatorSha256": sha256_file(Path(design.__file__)),
            "priorDiscoverySha256": prior["artifacts"]["discovery.jsonl"],
            "backgroundSha256": sha256_file(args.background / "manifest.json"),
            "models": {
                name: {
                    "id": spec.model_id,
                    "revision": spec.revision,
                    "tokenizer_revision": spec.tokenizer_revision,
                }
                for name, spec in registry.items()
            },
            "artifacts": {
                name: sha256_file(args.output / name)
                for name in ("discovery.jsonl", "pools.json", "tokenization-audit.json")
            },
            "runtime": runtime_provenance(),
        },
    )
    (args.output / "PREPARED").write_text(sha256_file(args.output / "manifest.json") + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prior-discovery", "background", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
