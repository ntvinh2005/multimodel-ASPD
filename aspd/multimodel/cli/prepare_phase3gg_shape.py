"""Seal geometry-blocked fresh families without inspecting model outcomes."""

import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_phase3n_temporal import encode, reference
from aspd.multimodel.cli.evaluate_temporal_format import seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3 import phase3n_temporal as design

NAME_GROUPS = (
    ("Iris", "Jonah", "Noah", "Quinn", "Rosa", "Vera"),
    ("Carla", "Liam", "Umar", "Xavier", "Zoe"),
    ("Alice", "Bob", "Daniel", "Peter", "Simon"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "registration", "output"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--split", choices=("gg_discovery", "gg_confirmation"), required=True)
    args = p.parse_args()
    reg, reg_sha = sealed(args.registration)
    _, tokens, meta = reference(args.config)
    if reg["naturalDesignSha256"] != meta["naturalDesignSha256"]:
        raise ValueError("geometry block requires the registered natural design")
    # The extra IDs have separate seed indices, independent of outcome or activity.
    for order, (split, n) in enumerate((("gg_shape_discovery", 12), ("gg_shape_confirmation", 24))):
        design.SPLITS[split] = n
        design.EVENTS[split] = (("report", "ledger"), ("invoice", "certificate"))[order]
    split = args.split.replace("gg_", "gg_shape_")
    original = design.NAMES
    variants = []
    try:
        for pool in NAME_GROUPS:
            design.NAMES = pool
            by_family = defaultdict(list)
            for row in design.generate(split, ("n1", "n5_color")):
                by_family[row["family"]].append({**row, "split": args.split})
            variants.append(by_family)
    finally:
        design.NAMES = original
    result = []
    audit = []
    for i, family in enumerate(sorted(variants[0])):
        matched = None
        for shift in range(len(variants)):
            k = (i + shift) % len(variants)
            rows = [encode(r, tokens) for r in variants[k][family]]
            controls = [r for r in rows if r["task"] == "n1" and r["variant"] == "core"]
            by_format = defaultdict(list)
            for r in controls:
                by_format[r["format"]].append(r)
            if all(
                len(cell) == 2
                and all(
                    cell[0]["native"][m]["receiver"] == cell[1]["native"][m]["receiver"]
                    for m in design.GG_MODELS
                )
                for fmt, cell in by_format.items()
                if fmt in design.PRIMARY_FORMATS
            ):
                matched = k
                result.extend(rows)
                break
        audit.append({"family": family, "shape_group": matched})
    if any(row["shape_group"] is None for row in audit):
        raise ValueError(f"failed shape matching: {audit}")
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "cohort.jsonl", result)
    write_json(
        args.output / "geometry.json",
        {
            "families": audit,
            "name_blocks": NAME_GROUPS,
            "selection": "native receiver shape only, before observing support or model outputs",
        },
    )
    seal(
        args.output,
        {
            **meta,
            "split": args.split,
            "freezeSha256": reg_sha,
            "cohort_kind": "geometry_blocked",
            "families": len(audit),
            "tasks": ["n1", "n5_color"],
        },
        ["cohort.jsonl", "geometry.json"],
    )


if __name__ == "__main__":
    main()
