"""Seal the Experiment A prompt split and canonical pooling plan on CPU."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import seal
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3 import temporal_context_roles as design
from aspd.multimodel.v3.negation import pack_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "output", "background", "previous-examples"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    spec, ref = read_contract(args.config)
    registry, tokenizers = load_tokenizer_contract(ref)
    background_path = args.background / "manifest.json"
    background_sha = sha256_file(background_path)
    background = json.loads(background_path.read_text())
    if (
        (args.background / "COMPLETE").read_text().strip() != background_sha
        or background["stage"] != "background-pools"
        or background["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
    ):
        raise ValueError("natural background reference seal changed")
    with args.previous_examples.open() as handle:
        historical = {row["expression"].casefold() for row in csv.DictReader(handle)}
    groups, all_rows, rejected = {}, {}, []
    for split in ("discovery", "heldout"):
        groups[split] = []
        for rows in design.candidate_groups(split):
            original = rows[0]["expression"].casefold()
            if original in historical:
                rejected.append({"group": rows[0]["group"], "reason": "historical main expression"})
                continue
            try:
                records = [design.align_row(row, tokenizers) for row in rows]
                design.validate_group(records)
            except ValueError as error:
                rejected.append({"group": rows[0]["group"], "reason": str(error)})
                continue
            historical.add(original)
            groups[split].append(records)
            if len(groups[split]) == spec[f"{split}_groups"]:
                break
        if len(groups[split]) != spec[f"{split}_groups"]:
            raise ValueError(f"insufficient eligible groups for {split}: {rejected}")
        all_rows[split] = [r for group in groups[split] for r in group]
    plans = {}
    for split in groups:
        pools = pack_groups(groups[split], spec["task_anchors_per_pool"])
        first = spec[f"{split}_background_first"]
        plans[split] = []
        for index, pool in enumerate(pools, first):
            file = f"natural-pool-{index:04d}.json.gz"
            if background["artifacts"][file] != sha256_file(args.background / file):
                raise ValueError(f"natural background hash mismatch: {file}")
            plans[split].append({
                "pool": index, "background": file, "background_sha256": background["artifacts"][file],
                "example_ids": [r["example"]["id"] for r in pool],
                "task_anchors": sum(len(r["alignment"]["anchors"]) for r in pool),
            })
    if {p["pool"] for p in plans["discovery"]} & {p["pool"] for p in plans["heldout"]}:
        raise ValueError("discovery and held-out backgrounds overlap")
    args.output.mkdir()
    for split, rows in all_rows.items():
        _write_jsonl(args.output / f"{split}.jsonl", rows)
    write_json(args.output / "pools.json", plans)
    write_json(args.output / "rejected.json", rejected)
    seal(
        args.output,
        {
            "dataset": design.DATASET, "checkpointSha256": ref["checkpoint_manifest_sha256"],
            "configSha256": sha256_file(args.config), "backgroundSha256": background_sha,
            "historySha256": sha256_file(args.previous_examples), "designSha256A": sha256_file(Path(design.__file__)),
            "prepareSha256A": sha256_file(Path(__file__)), "splits": {
                s: {"families": len(groups[s]), "prompts": len(all_rows[s]), "pools": len(plans[s])}
                for s in groups
            },
            "models": {k: {"id": m.model_id, "revision": m.revision,
                           "tokenizer_revision": m.tokenizer_revision}
                       for k, m in registry.items()},
        },
        ("discovery.jsonl", "heldout.jsonl", "pools.json", "rejected.json"),
    )
    print(json.dumps({s: (len(groups[s]), len(all_rows[s]), len(plans[s])) for s in groups}))


if __name__ == "__main__":
    main()
