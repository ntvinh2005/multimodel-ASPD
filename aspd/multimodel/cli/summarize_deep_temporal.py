"""Summarize complete sealed discovery screens by form, operation and control."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_deep_temporal import PROPOSAL
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap

PRIMARY = {
    "t1-implicit-intervals-v2": ("implicit_month", ("start", "end", "duration", "contains")),
    "t2-reference-frames-v2": ("relative", ("reference", "offset", "direction", "target")),
}


def aggregate(scores, examples):
    cells = defaultdict(list)
    for score in scores:
        example = examples[score["example"]]
        meta = example["metadata"]
        form = meta.get("form", meta.get("domain", "unspecified"))
        for group in ("all", example["variant"].rsplit("-", 1)[0]):
            key = (form, example["operation"], example["mode"], group)
            cells[key].append(score)
    result = []
    for (form, operation, mode, group), rows in sorted(cells.items()):
        result.append(
            {
                "form": form,
                "operation": operation,
                "mode": mode,
                "group": group,
                "prompts": len(rows),
                "ties": sum(r["correct"] is None for r in rows),
                "correct": sum(r["correct"] is True for r in rows),
                "accuracy": paired_bootstrap(
                    (r["family"], 0.5 if r["correct"] is None else float(r["correct"]))
                    for r in rows
                ),
                "margin": paired_bootstrap((r["family"], r["margin"]) for r in rows),
            }
        )
    return result


def analyze(prepared_dir, screen_dir):
    prepared, prepared_sha = sealed(prepared_dir)
    screen, screen_sha = sealed(screen_dir)
    if screen["preparedSha256"] != prepared_sha or screen["split"] != "discovery":
        raise ValueError("screen and discovery preparation differ")
    if screen["benchmark"]:
        raise ValueError("a partial benchmark cannot qualify an operation")
    examples = {r["id"]: r for r in jsonl(prepared_dir / "discovery.jsonl")}
    scores = list(jsonl(screen_dir / "scores.jsonl"))
    if len(examples) != len(scores) or set(examples) != {r["example"] for r in scores}:
        raise ValueError("incomplete discovery scores")
    for score in scores:
        case = examples[score["example"]]
        if any(score[k] != case[k] for k in ("operation", "family", "mode")):
            raise ValueError("score identity mismatch")
    cells = aggregate(scores, examples)
    form, operations = PRIMARY[prepared["dataset"]]
    qualifying = []
    for op in operations:
        primary = {
            r["mode"]: r["accuracy"]
            for r in cells
            if (r["form"], r["operation"], r["group"]) == (form, op, "all")
        }
        if all(
            q["n"] == screen["families"]
            and q["mean"] >= PROPOSAL[f"{mode}_accuracy_min"]
            and q["ci95"][0] > PROPOSAL["primary_ci_lower_vs_chance"]
            for mode, q in primary.items()
        ) and set(primary) == {"literal", "forced"}:
            qualifying.append(op)
    return {
        "dataset": prepared["dataset"],
        "model": screen["model"],
        "screen_sha256": screen_sha,
        "prepared_sha256": prepared_sha,
        "primary_form": form,
        "prompts": len(scores),
        "families": screen["families"],
        "qualification_rule": PROPOSAL,
        "qualifying_operations": qualifying,
        "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "screen", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, analyze(args.prepared, args.screen))


if __name__ == "__main__":
    main()
