"""Seal C2 discovery prompts, backing pools, and model-native anchor checks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, sealed, verified
from aspd.multimodel.cli.cache_interval_background import cache_name
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.prepare_endpoint_binding import native_endpoints
from aspd.multimodel.cli.prepare_interval_extension import write_rows
from aspd.multimodel.cli.prepare_temporal import prepare_example
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3 import ordered_symbols as design
from aspd.multimodel.v3.negation import pack_groups


def audit(rows):
    counts = Counter()
    by_key = {
        (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r for r in rows
    }
    pairs = [("assigned", *p) for p in design.CONTEXT_PAIRS]
    pairs.extend((domain, *p) for domain in design.NATURAL for p in design.NATURAL_PAIRS)
    for domain, first, second, label in pairs:
        if (domain, first) not in by_key or (domain, second) not in by_key:
            continue
        left_row, right_row = (by_key[domain, k] for k in (first, second))
        for model, sites in left_row["endpoints"].items():
            for role, left in sites.items():
                right = right_row["endpoints"][model].get(role)
                if right is None:
                    continue
                key = f"{domain}/{label}/{model}/{role}"
                counts[key + "/pairs"] += 1
                counts[key + "/tokens_match"] += left["token_ids"] == right["token_ids"]
                counts[key + "/positions_match"] += left["position"] == right["position"]
                counts[key + "/tokens_and_positions_match"] += (
                    left["token_ids"] == right["token_ids"]
                    and left["position"] == right["position"]
                )
    return counts


def prepare(args):
    config, reference = read_contract(args.config)
    if (
        config["experiment_id"] != design.DATASET
        or config["dataset"]["discovery_families"] != design.FAMILIES
        or reference["checkpoint_manifest_sha256"] != CHECKPOINT
    ):
        raise ValueError("Unexpected C2 discovery cohort or checkpoint")
    cache = sealed(args.background, "COMPLETE")
    if cache["stage"] != "background-pools":
        raise ValueError("Expected sealed natural background pools")
    registry, tokenizers = load_tokenizer_contract(reference)
    cap = config["dataset"]["max_sequence_tokens"]
    budget = reference["batch_topk"]["task_anchor_budget_per_pool"]
    seen = set()
    flat, inventory = [], []
    counts, labels = Counter(), Counter()

    def aligned(group):
        result = []
        for example in group:
            if example["prompt"] in seen:
                raise ValueError(f"Duplicate prompt: {example['example_id']}")
            seen.add(example["prompt"])
            row = prepare_example(example, tokenizers, cap, design.DATASET)
            if row["unavailable_spans"]:
                raise ValueError(f"Unaligned endpoints: {example['example_id']}")
            row["endpoints"] = native_endpoints(row, tokenizers, cap)
            if example["expected"]:
                labels[f"{example['metadata']['condition']}/{example['expected']}"] += 1
            result.append(row)
        return result

    for family, context, natural in design.examples(config["seed"]):
        context, natural = aligned(context), aligned(natural)
        natural_by_domain = [
            [r for r in natural if r["example"]["metadata"]["domain"] == domain]
            for domain in design.NATURAL
        ]
        groups = [*pack_groups([context], budget), *pack_groups(natural_by_domain, budget)]
        for group in groups:
            # Reserve the original endpoint-binding confirmation coordinates
            # 536–559. These are independent natural background snapshots only.
            background = design.FIRST_POOL + len(inventory)
            if background >= 536:
                raise ValueError("C2 discovery cannot access reserved legacy pool coordinates")
            verified(args.background, cache, cache_name(background))
            flat.extend(group)
            inventory.append(
                {
                    "background": background,
                    "family": family,
                    "examples": [row["example"]["example_id"] for row in group],
                    "task_anchors": sum(len(row["alignment"]["anchors"]) for row in group),
                }
            )
        counts.update(audit(context + natural))

    args.output.mkdir(parents=True)
    write_rows(args.output / "discovery.jsonl", flat)
    write_json(args.output / "pools.json", inventory)
    write_json(
        args.output / "tokenization-audit.json",
        {"matched_contrasts": dict(counts), "behavior_label_counts": dict(labels)},
    )
    write_json(
        args.output / "manifest.json",
        {
            "dataset": design.DATASET,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(args.config),
            "generatorSha256": sha256_file(Path(design.__file__)),
            "backgroundSha256": sha256_file(args.background / "manifest.json"),
            "examples": len(flat),
            "families": design.FAMILIES,
            "models": {
                key: {
                    "id": spec.model_id,
                    "revision": spec.revision,
                    "tokenizer_revision": spec.tokenizer_revision,
                }
                for key, spec in registry.items()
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
    for flag in ("config", "background", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
