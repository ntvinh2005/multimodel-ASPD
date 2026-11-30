"""Freeze all six Temporal matched experiments and verify the pinned tokenizers."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from aspd.multimodel.cli.collect_aspd_semantic_contributions import token_offsets
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.v3 import temporal, temporal_phase2
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import MODEL_ORDER, _alignment_payload, _one_token_continuation
from aspd.multimodel.v3.negation import pack_groups


def prepare_example(example, tokenizers, max_length, dataset=temporal.DATASET):
    prompt = example["prompt"]
    group = f"{dataset}/{example['split']}/{example['family']}/{example['condition']}"
    result = align_canonical_text(
        prompt, document_id=example["example_id"], source_group=group,
        tokenizers=tokenizers, model_order=MODEL_ORDER, max_length=max_length,
    )
    anchors = {anchor.character_boundary: anchor for anchor in result.anchors}
    if any(doc.truncated for doc in result.tokenized.values()) or len(prompt) not in anchors:
        raise ValueError(f"truncated or unavailable final anchor: {example['example_id']}")
    exact = [s["stop"] for s in example["spans"] if s["stop"] in anchors]
    missing = [s for s in example["spans"] if s["stop"] not in anchors]
    payload = _alignment_payload(result)
    models = {}
    for model in MODEL_ORDER:
        native = result.tokenized[model]
        offsets = token_offsets(tokenizers[model], prompt, tuple(native.input_ids), max_length)
        for anchor in payload["anchors"]:
            pos = anchor["positions"][model]
            start, stop = offsets[pos["token_index"]]
            if stop != anchor["character_boundary"]:
                raise ValueError("native token boundary changed")
            pos.update(start=start, stop=stop)
        position = anchors[len(prompt)].positions[model].token_index
        tokens = {}
        for label, continuation in example["continuations"].items():
            tokens[label], prediction_position = _one_token_continuation(tokenizers[model], prompt, continuation)
            if prediction_position != position:
                raise ValueError("answer token prefix does not match the final aligned anchor")
        if len(set(tokens.values())) != len(tokens):
            raise ValueError("answer labels collide")
        models[model] = {
            "input_ids": list(native.input_ids), "attention_mask": list(native.attention_mask),
            "candidate_token_ids": tokens, "prediction_token_index": position,
        }
    return {
        "example": example, "models": models, "alignment": payload,
        "required_boundaries": sorted({len(prompt), *exact}),
        "unavailable_spans": missing, "final_anchor_id": anchors[len(prompt)].anchor_id,
    }


def dataset_for(spec):
    modules = {temporal.DATASET: temporal, temporal_phase2.DATASET: temporal_phase2}
    if spec["experiment_id"] == "temporal-conditional-computation-v1":
        from aspd.multimodel.v3 import temporal_conditional

        return temporal_conditional
    return modules[spec["experiment_id"]]


def prepare(config, output):
    spec, reference = read_contract(config)
    module = dataset_for(spec)
    registry, tokenizers = load_tokenizer_contract(reference)
    max_length = spec["dataset"]["max_sequence_tokens"]
    groups = {"discovery": [], "heldout": []}
    exploratory = spec["dataset"].get("exploratory_preparation")
    prior = set()
    additional = spec["dataset"].get("additional_exploratory_preparations", [])
    for path in ([exploratory] if exploratory else []) + additional:
        import json
        root = Path(path)
        prior_manifest = json.loads((root / "manifest.json").read_text())
        if (root / "PREPARED").read_text().strip() != sha256_file(root / "manifest.json"):
            raise ValueError("Expected a sealed earlier Temporal preparation")
        for split in groups:
            file = root / f"{split}.jsonl"
            if sha256_file(file) != prior_manifest["artifacts"][file.name]:
                raise ValueError("Earlier Temporal preparation changed")
            with file.open() as handle:
                prior.update(row["example"]["prompt"] for row in map(json.loads, handle))
    for group in module.generate(spec["seed"], spec["dataset"]["groups_per_subset_per_split"]):
        if any(example["prompt"] in prior for example in group):
            raise ValueError("New Temporal prompt duplicates an earlier dataset")
        verified = [prepare_example(e, tokenizers, max_length, module.DATASET) for e in group]
        if module is temporal_phase2 and group[0]["family"] == "routing":
            role_rows = [row for row in verified if row["example"]["condition"].startswith("role_")]
            for model in MODEL_ORDER:
                ids = set()
                for row in role_rows:
                    boundary = next(s["stop"] for s in row["example"]["spans"] if s["role"] == "source")
                    at = next((a for a in row["alignment"]["anchors"] if a["character_boundary"] == boundary), None)
                    if at is None:
                        raise ValueError("Missing original source anchor in routing role contrast")
                    ids.add(at["positions"][model]["token_id"])
                if len(ids) != 1:
                    raise ValueError("Same-expression routing role contrast changed the native token")
        groups[group[0]["split"]].append(verified)
    output.mkdir(parents=True, exist_ok=False)
    pools, coverage = {}, {}
    for split, groups_in_split in groups.items():
        # Interleave hypotheses before block packing to avoid family-specific pools.
        groups_in_split.sort(key=lambda rows: (rows[0]["example"]["group_id"].split("/")[-1],
                                             list(module.FAMILIES).index(rows[0]["example"]["family"])))
        rows = [row for group in groups_in_split for row in group]
        _write_jsonl(output / f"{split}.jsonl", rows)
        budget = reference["batch_topk"]["task_anchor_budget_per_pool"]
        pools[split] = [[row["example"]["example_id"] for row in p] for p in pack_groups(groups_in_split, budget)]
        coverage[split] = {
            "examples": len(rows), "groups": len(groups_in_split), "pools": len(pools[split]),
            "aligned_anchors": sum(len(row["alignment"]["anchors"]) for row in rows),
            "conditions": dict(Counter(f"{r['example']['family']}/{r['example']['condition']}" for r in rows)),
            "unavailable_exact_spans": dict(Counter(s["role"] for r in rows for s in r["unavailable_spans"])),
        }
    write_json(output / "pools.json", pools)
    write_json(output / "validation.json", coverage)
    write_json(output / "manifest.json", {
        "dataset": module.DATASET, "configSha256": sha256_file(config),
        "generatorSha256": sha256_file(Path(module.__file__)),
        "checkpointSha256": reference["checkpoint_manifest_sha256"],
        "models": {
            key: {"id": model.model_id, "revision": model.revision, "tokenizer_revision": model.tokenizer_revision}
            for key, model in registry.items()
        },
        "artifacts": {name: sha256_file(output / name) for name in ("discovery.jsonl", "heldout.jsonl", "pools.json", "validation.json")},
        "exploratoryPreparationSha256": sha256_file(Path(exploratory) / "manifest.json") if exploratory else None,
        **({"additionalExploratoryPreparationHashes": [sha256_file(Path(path) / "manifest.json") for path in additional]}
           if additional else {}),
        "source": runtime_provenance(),
    })
    (output / "PREPARED").write_text(sha256_file(output / "manifest.json") + "\n")
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.config, args.output))
