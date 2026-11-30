"""Freeze independent Phase III-GG2 confirmation candidates."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap

RULE = {
    "discovery": {
        "min_controlled_families": 4,
        "minimum_resolved_fraction": 0.90,
        "positive_paired_family_95ci_against_each_control": True,
        "require_both_native_and_reference_nonzero_same_sign": True,
    },
    "confirmation": {
        "min_independent_families": 12,
        "minimum_resolved_fraction": 0.90,
        "positive_paired_family_95ci_against_each_control": True,
        "numerical_multiplier": 10,
        "qualification": "physically isolated structural dependency; no semantic equivalence",
    },
}


def positive(interval):
    return interval["ci95"] and interval["ci95"][0] > 0


def v_targets(records, candidates):
    picked = []
    for feature in candidates:
        rows = [
            r
            for r in records
            if r.get("o_id") == feature and r["selected"] and r["learned"] is not None
        ]
        if len({r["family"] for r in rows}) < RULE["discovery"]["min_controlled_families"]:
            continue
        if sum(r["resolved"] for r in rows) < RULE["discovery"]["minimum_resolved_fraction"] * len(
            rows
        ):
            continue
        fits = []
        for peer in ("learned", "norm_control"):
            fits.append(
                positive(
                    paired_bootstrap((r["family"], abs(r["o_native"]) - abs(r[peer])) for r in rows)
                )
            )
        if all(fits):
            picked.append(feature)
    return picked


def q_targets(records, ordered):
    for k in (1, 2, 4, 8, 16):
        cases = {}
        for r in records:
            cases.setdefault(r["record"], {})[r["arm"]] = r
        eligible = [
            p
            for p in cases.values()
            if all(name in p for name in (f"top{k}", f"learned{k}", f"norm{k}"))
        ]
        if (
            len({p[f"top{k}"]["family"] for p in eligible})
            < RULE["discovery"]["min_controlled_families"]
        ):
            continue
        if sum(p[f"top{k}"]["resolved"] for p in eligible) < RULE["discovery"][
            "minimum_resolved_fraction"
        ] * len(eligible):
            continue
        advances = []
        for peer in (f"learned{k}", f"norm{k}"):
            advances.append(
                positive(
                    paired_bootstrap(
                        (
                            p[f"top{k}"]["family"],
                            p[f"top{k}"]["route_native"] - p[peer]["route_native"],
                        )
                        for p in eligible
                    )
                )
            )
        if all(advances):
            return ordered[:k]
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tag", default="discovery")
    args = p.parse_args()
    _, psha = sealed(args.prepared)
    targets = {}
    sources = {}
    for m in ("gemma", "granite"):
        targets[m] = {}
        for mode in ("q", "v"):
            path = args.runs / f"{mode}-{m}-{args.tag}"
            if not (path / "COMPLETE").exists():
                targets[m][mode] = []
                continue
            _, digest = sealed(path)
            sources[f"{m}:{mode}"] = digest
            result = json.loads((path / "summary.json").read_text())
            rows = list(jsonl(path / "records.jsonl"))
            targets[m][mode] = (
                v_targets(rows, result["o_candidates"])
                if mode == "v"
                else q_targets(rows, result["q_order"])
            )
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "rule.json", RULE)
    seal(
        args.output,
        {"split": "gg2_freeze", "preparedSha256": psha, "targets": targets, "discovery": sources},
        ["rule.json"],
    )
    print(targets)


if __name__ == "__main__":
    main()
