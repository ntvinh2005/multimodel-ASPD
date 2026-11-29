"""Compare isolated native responses on matched inputs without mixing inactive support."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.temporal_format import paired_ci


def response_statistics(rows, boundaries):
    measured = [r for r in rows if r.get("status") == "measured" and r["target"] == r["receiver"]]
    matched = {(r["circuit"], r["arm"], r["id"], r["source"], r["receiver"]): r for r in measured}

    def active(row):
        return row is not None and row["patch_gate_active"] and row["target_gate_active"]

    def intervals(values):
        return paired_ci([np.mean(x) for x in values.values()])

    out = []
    for b in boundaries:
        for edge in b["edges"]:
            source, target = edge["source"], edge["target"]
            candidate = [r for r in measured if (r["circuit"], r["arm"], r["source"], r["receiver"]) ==
                         (b["id"], "candidate", source, target)]
            by_format = {}
            for fmt in ("day_first", "iso"):
                rows_fmt = [r for r in candidate if r["format"] == fmt]
                values, controls = defaultdict(list), defaultdict(list)
                shared = 0
                for row in rows_fmt:
                    if active(row):
                        values[row["group"]].append(row["response"])
                    if b["control"] is None:
                        continue
                    other = matched.get((b["id"], "control", row["id"], b["control"][source], b["control"][target]))
                    if active(row) and active(other):
                        shared += 1
                        controls[row["group"]].append(abs(row["response"]) - abs(other["response"]))
                by_format[fmt] = {"measured": len(rows_fmt), "both_active": sum(active(r) for r in rows_fmt),
                                  "signed_response": intervals(values),
                                  "paired_absolute_minus_control": intervals(controls),
                                  "paired_control_active_inputs": shared}
            pairs = {}
            for row in candidate:
                if not active(row):
                    continue
                cell, suffix, query = row["id"].rsplit("/", 3)[1:]
                same_date = 0 if cell in ("A", "B") else 1
                key = row["group"], same_date, suffix, query
                pairs.setdefault(key, {})[row["format"]] = row["response"]
            diffs = defaultdict(list)
            for (group, _, _, _), pair in pairs.items():
                if set(pair) == {"day_first", "iso"}:
                    diffs[group].append(pair["day_first"] - pair["iso"])
            out.append({"circuit": b["id"], "source": source, "target": target, "formats": by_format,
                        "paired_day_first_minus_iso": intervals(diffs)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("results", "plan", "output"):
        parser.add_argument("--" + f, type=Path, required=True)
    args = parser.parse_args()
    results, source = sealed(args.results)
    _plan, plan = sealed(args.plan)
    if results["planSha256"] != plan:
        raise ValueError("cannot compare exact responses from another boundary")
    rows = list(jsonl(args.results / "responses.jsonl"))
    boundaries = json.loads((args.plan / "boundaries.json").read_text())
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "comparisons.json", response_statistics(rows, boundaries))
    seal(args.output, {"dataset": results["dataset"], "exactResultsSha256": source, "planSha256": plan},
         ["comparisons.json"])


if __name__ == "__main__":
    main()
