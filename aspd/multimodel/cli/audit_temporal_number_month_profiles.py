"""Report A2 gate support at the written month and size of observed contrasts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.cli.summarize_temporal_number_month import ci
from aspd.multimodel.posthoc.artifacts import write_json

PROBES = (
    "n0_m0",
    "n1_m0",
    "n0_m1",
    "ordinal_date",
    "month_only",
    "reversed",
    "code0",
    "quantity0",
    "nonmonth",
)
CONTRASTS = {
    "day_changed_tens": "n1_m0",
    "day_same_tens": "n2_m0",
    "month_alternative": "n0_m1",
    "paraphrase_same_numeral": "paraphrase0",
    "code_same_surface": "code0",
}


def measure(rows):
    probes = defaultdict(dict)
    for row in rows:
        point = "complete" if row["condition"] == "nonmonth" else "month"
        if row["point"] == point:
            probes[row["model"], row["component"], row["family"]][row["condition"]] = row
    readings = defaultdict(lambda: defaultdict(dict))
    for (model, component, family), group in probes.items():
        index = readings[f"{model}/{component}"]
        for probe in PROBES:
            row = group[probe]
            index[f"support/{probe}"][family] = [int(row["active"])]
        clean = group["n0_m0"]["ungated_normalized"]
        for name, probe in CONTRASTS.items():
            diff = group[probe]["ungated_normalized"] - clean
            index[f"absolute_ungated/{name}"][family] = [abs(diff)]
    return {
        row: {name: ci(vals) for name, vals in stats.items()} for row, stats in readings.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, digest = sealed(args.run)
    write_json(
        args.output,
        {"measurementSha256": digest, "details": measure(jsonl(args.run / "profiles.jsonl"))},
    )


if __name__ == "__main__":
    main()
