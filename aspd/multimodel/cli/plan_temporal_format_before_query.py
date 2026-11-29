"""Nominate pre-query Experiment B sites inside the frozen ASPD layer coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import nominate, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_negation import MODEL_LAYERS
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.temporal_format import DATASET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suffix-only", action="store_true")
    args = parser.parse_args()
    measure, digest = sealed(args.source)
    if (measure["dataset"], measure["mode"], measure["split"], measure["smoke"]) != (
            DATASET, "measure", "discovery", False):
        raise ValueError("pre-query localization requires the full discovery layer scan")
    rows = json.loads((args.source / "summary.json").read_text())
    points = ("suffix_midpoint", "suffix_completion") if args.suffix_only else (
        "date_completion", "suffix_midpoint", "suffix_completion",
    )
    eligible = [
        row for row in rows
        if row["point"] in points and row["layer"] in MODEL_LAYERS[row["model"]]
    ]
    plan = nominate(eligible)
    if {x["field"] for x in plan} != {"day", "month", "year"}:
        raise ValueError("pre-query sites are missing from the native discovery scan")
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "locations.json", plan)
    seal(args.output, {**{k: measure[k] for k in ("dataset", "checkpointSha256", "configSha256", "models",
           "mode", "split", "preparedSha256", "smoke")},
           "locations": plan, "derivedFromSha256": digest, "plannerSha256": sha256_file(Path(__file__)),
           "coverage": "pre-query points within the eight frozen ASPD layers",
           "eligiblePoints": points}, ["locations.json"])


if __name__ == "__main__":
    main()
