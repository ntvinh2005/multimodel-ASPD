"""Seal A2 factorial examples and disjoint natural background pool plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

from aspd.multimodel.cli.evaluate_temporal_format import seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import temporal_number_month as design
from aspd.multimodel.v3.negation import pack_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "background", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    spec, ref = read_contract(args.config)
    registry, tokenizers = load_tokenizer_contract(ref)
    background, background_sha = sealed(args.background)
    if background["stage"] != "background-pools" or (
        background["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
    ):
        raise ValueError("background cache does not match the checkpoint")
    plans, groups, rejected = {}, {}, []
    existing_text = set()
    for split in ("discovery", "heldout"):
        accepted = []
        for rows in design.families(split, spec["seed"]):
            if rows[0]["prompt"] in existing_text:
                continue
            try:
                records = [design.aligned_record(row, tokenizers) for row in rows]
                design.validate_family(records)
            except ValueError as error:
                rejected.append({"family": rows[0]["group"], "reason": str(error)})
                continue
            existing_text.add(rows[0]["prompt"])
            accepted.append(records)
            if len(accepted) == spec[f"{split}_groups"]:
                break
        if len(accepted) != spec[f"{split}_groups"]:
            raise ValueError(f"insufficient token-matched {split} families: {rejected[-8:]}")
        groups[split] = [r for g in accepted for r in g]
        plans[split] = []
        for pool, records in enumerate(
            pack_groups(accepted, spec["task_anchors_per_pool"]), spec[f"{split}_background_first"]
        ):
            name = f"natural-pool-{pool:04d}.json.gz"
            plans[split].append(
                {
                    "pool": pool,
                    "background": name,
                    "background_sha256": background["artifacts"][name],
                    "example_ids": [r["example"]["id"] for r in records],
                    "task_anchors": sum(len(r["alignment"]["anchors"]) for r in records),
                }
            )
    if {p["pool"] for p in plans["discovery"]} & {p["pool"] for p in plans["heldout"]}:
        raise ValueError("natural backgrounds overlap across A2 splits")
    args.output.mkdir()
    for split, records in groups.items():
        _write_jsonl(args.output / f"{split}.jsonl", records)
    write_json(args.output / "pools.json", plans)
    write_json(args.output / "rejections.json", rejected)
    metadata = {
        "dataset": design.DATASET,
        "configSha256": sha256_file(args.config),
        "checkpointSha256": ref["checkpoint_manifest_sha256"],
        "backgroundSha256": background_sha,
        "preparationSha256": sha256_file(Path(__file__)),
        "designSha256A2": sha256_file(Path(design.__file__)),
        "models": {
            key: {
                "id": m.model_id,
                "revision": m.revision,
                "tokenizer_revision": m.tokenizer_revision,
            }
            for key, m in registry.items()
        },
        "splits": {
            split: {
                "families": spec[f"{split}_groups"],
                "prompts": len(groups[split]),
                "pools": len(plans[split]),
            }
            for split in groups
        },
        "seconds": monotonic() - start,
    }
    seal(
        args.output, metadata, ("discovery.jsonl", "heldout.jsonl", "pools.json", "rejections.json")
    )
    print(json.dumps(metadata["splits"]), flush=True)


if __name__ == "__main__":
    main()
