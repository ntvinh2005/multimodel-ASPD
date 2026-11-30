"""Prepare disjoint Experiment C splits with exact per-model anchor coordinates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, sealed, verified
from aspd.multimodel.cli.cache_interval_background import cache_name
from aspd.multimodel.cli.collect_aspd_semantic_contributions import token_offsets
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.prepare_interval_extension import write_rows
from aspd.multimodel.cli.prepare_temporal import prepare_example
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3.endpoint_binding import BACKGROUND, DATASET, FAMILIES, examples

CONTRASTS = (
    ("reference", "first_changed"),
    ("reference", "second_changed"),
    ("reference", "translated"),
    ("reference", "between"),
    ("reference", "mentions"),
    ("reference", "product_ids"),
    ("multi_reference", "multi_swapped_first"),
)


def native_endpoints(row, tokenizers, cap):
    result = {}
    example = row["example"]
    aligned = {a["character_boundary"]: a for a in row["alignment"]["anchors"]}
    for model, tokenizer in tokenizers.items():
        ids = tuple(row["models"][model]["input_ids"])
        offsets = token_offsets(tokenizer, example["prompt"], ids, cap)
        result[model] = {}
        for span in example["spans"]:
            if span["role"] == "separator":
                continue
            anchor = aligned[span["stop"]]
            result[model][span["role"]] = {
                "anchor": anchor["anchor_id"],
                "position": anchor["positions"][model]["token_index"],
                "token_ids": [
                    ids[i]
                    for i, (left, right) in enumerate(offsets)
                    if left < span["stop"] and right > span["start"]
                ],
            }
    return result


def check_contrasts(rows):
    index = {
        (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r for r in rows
    }
    report = Counter()
    for domain in ("temporal", "price"):
        for a, b in CONTRASTS:
            left, right = [index[domain, c]["endpoints"] for c in (a, b)]
            for model in left:
                for role in ("first_endpoint", "second_endpoint"):
                    x, y = left[model][role], right[model][role]
                    k = f"{domain}/{b}/{model}/{role}"
                    report[k + "/n"] += 1
                    report[k + "/matched_position"] += x["position"] == y["position"]
                    report[k + "/matched_token_count"] += len(x["token_ids"]) == len(y["token_ids"])
                    report[k + "/matched_token_ids"] += x["token_ids"] == y["token_ids"]
    return report


def run(args):
    config, reference = read_contract(args.config)
    if config["experiment_id"] != DATASET or reference["checkpoint_manifest_sha256"] != CHECKPOINT:
        raise ValueError("Unexpected Experiment C contract")
    if (
        config["dataset"]["discovery_families"],
        config["dataset"]["confirmation_families"],
    ) != tuple(FAMILIES.values()):
        raise ValueError("Family limits differ from the declared experiment")
    registry, tok = load_tokenizer_contract(reference)
    cap = config["dataset"]["max_sequence_tokens"]
    previous = sealed(args.prior, "PREPARED")
    prior_prompts = set()
    for split in FAMILIES:
        with verified(args.prior, previous, f"{split}.jsonl").open() as inp:
            prior_prompts.update(r["example"]["prompt"] for r in map(json.loads, inp))
    cache = sealed(args.background, "COMPLETE")
    if cache["stage"] != "background-pools" or cache["checkpointSha256"] != CHECKPOINT:
        raise ValueError("Expected the previous Experiment C natural-background cache")
    split_rows = {s: [] for s in FAMILIES}
    coverage = {s: Counter() for s in FAMILIES}
    names = []
    for family in examples(config["seed"]):
        split = family[0]["split"]
        pool = BACKGROUND[split][len(split_rows[split])]
        verified(args.background, cache, cache_name(pool))
        rows = []
        for e in family:
            if e["prompt"] in prior_prompts:
                raise ValueError("Duplicate prompt across the experiment sets")
            prior_prompts.add(e["prompt"])
            row = prepare_example(e, tok, cap, DATASET)
            if row["unavailable_spans"]:
                raise ValueError(f"Unaligned marked endpoints: {e['example_id']}")
            row["endpoints"] = native_endpoints(row, tok, cap)
            rows.append(row)
        anchors = sum(len(row["alignment"]["anchors"]) for row in rows)
        if anchors > reference["batch_topk"]["task_anchor_budget_per_pool"]:
            raise ValueError("A matched family exceeds the fixed task budget")
        coverage[split].update(check_contrasts(rows))
        split_rows[split].append((pool, rows))
    args.output.mkdir()
    inventories = {}
    for split, packs in split_rows.items():
        name = f"{split}.jsonl"
        write_rows(args.output / name, [r for _, pack in packs for r in pack])
        names.append(name)
        inventories[split] = [
            {"background": i, "examples": [r["example"]["example_id"] for r in pack]}
            for i, pack in packs
        ]
    write_json(args.output / "pools.json", inventories)
    write_json(args.output / "tokenization-audit.json", {s: dict(c) for s, c in coverage.items()})
    names.extend(("pools.json", "tokenization-audit.json"))
    write_json(
        args.output / "manifest.json",
        {
            "dataset": DATASET,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(args.config),
            "sourceSha256": sha256_file(Path(__file__)),
            "generatorSha256": sha256_file(Path(__file__).parents[1] / "v3/endpoint_binding.py"),
            "priorPreparationSha256": sha256_file(args.prior / "manifest.json"),
            "backgroundSha256": sha256_file(args.background / "manifest.json"),
            "models": {
                name: {"revision": spec.revision, "tokenizer_revision": spec.tokenizer_revision}
                for name, spec in registry.items()
            },
            "artifacts": {n: sha256_file(args.output / n) for n in names},
            "runtime": runtime_provenance(),
        },
    )
    (args.output / "PREPARED").write_text(sha256_file(args.output / "manifest.json") + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prior", "background", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
