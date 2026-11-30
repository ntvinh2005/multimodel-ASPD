"""Prepare pinned tokenizer-aligned Experiment C prompts and fixed task pools."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, sealed, verified
from aspd.multimodel.cli.collect_aspd_semantic_contributions import token_offsets
from aspd.multimodel.cli.measure_temporal_conditional_behavior import answer_suffix
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.prepare_temporal import prepare_example
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3.interval_extension import CONTRASTS, DATASET, DOMAINS, generate
from aspd.multimodel.v3.negation import pack_groups


def write_rows(path, rows):
    with path.open("x") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
            )


def matched_token_audit(groups):
    result = Counter()
    for group in groups:
        rows = {r["example"]["condition"]: r for r in group}
        for domain in DOMAINS:
            for contrast, pair in CONTRASTS.items():
                keys = [f"{domain}-{condition}" for condition in pair]
                keys = [
                    "temporal-product_ids" if key.endswith("-product_ids") else key for key in keys
                ]
                left, right = [rows[key] for key in keys]
                for role in ("first_endpoint", "second_endpoint"):
                    native = []
                    for row in (left, right):
                        span = next((s for s in row["example"]["spans"] if s["role"] == role), None)
                        if span is None:
                            break
                        anchor = next(
                            p
                            for p in row["alignment"]["anchors"]
                            if p["character_boundary"] == span["stop"]
                        )
                        native.append((span, anchor))
                    if len(native) != 2:
                        continue
                    for model in left["models"]:
                        spans = []
                        for row, (span, anchor) in zip((left, right), native, strict=True):
                            end = anchor["positions"][model]["token_index"]
                            spans.append(
                                (
                                    row["example"]["prompt"][span["start"] : span["stop"]],
                                    end,
                                    row["endpoint_token_ids"][model][role],
                                )
                            )
                        base = f"{domain}/{contrast}/{role}/{model}"
                        result[base + "/pairs"] += 1
                        result[base + "/same_native_end_position"] += spans[0][1] == spans[1][1]
                        result[base + "/same_native_token_length"] += len(spans[0][2]) == len(
                            spans[1][2]
                        )
                        if spans[0][0] == spans[1][0]:
                            result[base + "/same_value"] += 1
                            result[base + "/same_value_and_native_token_ids"] += (
                                spans[0][2] == spans[1][2]
                            )
    return dict(result)


def run(args):
    config, ref = read_contract(args.config)
    if config["experiment_id"] != DATASET or ref["checkpoint_manifest_sha256"] != CHECKPOINT:
        raise ValueError("Wrong Experiment C dataset or checkpoint")
    registry, tokenizers = load_tokenizer_contract(ref)
    maximum = config["dataset"]["max_sequence_tokens"]
    prior = Path(config["dataset"]["prior_preparation"])
    old = sealed(prior, "PREPARED")
    historical = {
        json.loads(line)["example"]["prompt"]
        for split in ("discovery", "heldout")
        for line in verified(prior, old, f"{split}.jsonl").open()
    }
    by_split = {s: {"interval": [], "interval_behavior": []} for s in ("discovery", "heldout")}
    references = {s: set() for s in by_split}
    missing_native_answers = Counter()
    for examples in generate(config["seed"], config["dataset"]["groups_per_subset_per_split"]):
        split = examples[0]["split"]
        family = examples[0]["family"]
        group = []
        for e in examples:
            if e["prompt"] in historical:
                raise ValueError("A new prompt duplicates Phase 2")
            references[split].update(
                v
                for v in (e["metadata"]["first_mentioned"], e["metadata"]["second_mentioned"])
                if v is not None
            )
            row = prepare_example(e, tokenizers, maximum, DATASET)
            if row["unavailable_spans"]:
                raise ValueError(
                    f"missing aligned endpoint, marker or query: {e['example_id']}:{row['unavailable_spans']}"
                )
            endpoint_ids = {}
            for model, tokenizer in tokenizers.items():
                ids = tuple(row["models"][model]["input_ids"])
                offsets = token_offsets(tokenizer, e["prompt"], ids, maximum)
                endpoint_ids[model] = {
                    s["role"]: [
                        ids[i]
                        for i, (start, stop) in enumerate(offsets)
                        if start < s["stop"] and stop > s["start"]
                    ]
                    for s in e["spans"]
                    if s["role"] in ("first_endpoint", "second_endpoint")
                }
                if any(not values for values in endpoint_ids[model].values()):
                    raise ValueError("A marked endpoint has no native token IDs")
            row["endpoint_token_ids"] = endpoint_ids
            if family == "interval_behavior":
                for model, tokenizer in tokenizers.items():
                    for label in ("raw_answer", "raw_foil"):
                        try:
                            prefix, suffix = answer_suffix(
                                tokenizer, e["metadata"]["natural_prefix"], e["metadata"][label]
                            )
                            if len(prefix) + len(suffix) > maximum:
                                raise ValueError("literal-answer sequence exceeds cap")
                        except ValueError:
                            missing_native_answers[f"{split}/{model}/{label}"] += 1
            group.append(row)
        by_split[split][family].append(group)
    if references["discovery"] & references["heldout"]:
        raise ValueError("Numerical families overlap between splits")

    args.output.mkdir()
    names, pools, coverage = [], {}, {}
    for split, families in by_split.items():
        rows = [row for group in families["interval"] for row in group]
        behavior = [row for group in families["interval_behavior"] for row in group]
        budget = ref["batch_topk"]["task_anchor_budget_per_pool"]
        pools[split] = [
            [r["example"]["example_id"] for r in group]
            for group in pack_groups(families["interval"], budget)
        ]
        by_pool = {key: i for i, keys in enumerate(pools[split]) for key in keys}
        if any(
            len({by_pool[r["example"]["example_id"]] for r in group}) != 1
            for group in families["interval"]
        ):
            raise ValueError("A numeric family spans BatchTopK pools")
        for name, selected in [(f"{split}.jsonl", rows), (f"{split}-behavior.jsonl", behavior)]:
            write_rows(args.output / name, selected)
            names.append(name)
        coverage[split] = {
            "numeric_families": len(families["interval"]),
            "component_prompts": len(rows),
            "behavior_prompts": len(behavior),
            "task_pools": len(pools[split]),
            "aligned_anchors": sum(len(r["alignment"]["anchors"]) for r in rows),
            "matched_native_positions": matched_token_audit(families["interval"]),
        }
    write_json(args.output / "pools.json", pools)
    write_json(
        args.output / "validation.json",
        {"splits": coverage, "missing_literal_targets": dict(missing_native_answers)},
    )
    names.extend(("pools.json", "validation.json"))
    write_json(
        args.output / "manifest.json",
        {
            "dataset": DATASET,
            "configSha256": sha256_file(args.config),
            "checkpointSha256": CHECKPOINT,
            "generatorSha256": sha256_file(Path(__file__).parents[1] / "v3/interval_extension.py"),
            "priorPreparationSha256": sha256_file(prior / "manifest.json"),
            "models": {
                key: {
                    "id": model.model_id,
                    "revision": model.revision,
                    "tokenizer_revision": model.tokenizer_revision,
                }
                for key, model in registry.items()
            },
            "artifacts": {name: sha256_file(args.output / name) for name in names},
            "runtime": runtime_provenance(),
        },
    )
    (args.output / "PREPARED").write_text(sha256_file(args.output / "manifest.json") + "\n")
    print(
        args.output,
        {
            k: {n: v for n, v in d.items() if n != "matched_native_positions"}
            for k, d in coverage.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
