"""Seal counterfactual native coordinates after independent behavior qualification."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from aspd.multimodel.cli.evaluate_phase3_temporal import DATASET
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.phase3_native_design import native_pair_inventory, qualified_level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "discovery-lock", "confirmation-lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prep, digest = sealed(args.prepared)
    discovery, discovery_sha = sealed(args.discovery_lock)
    confirmation, confirmation_sha = sealed(args.confirmation_lock)
    decision = json.loads((args.confirmation_lock / "decision.json").read_text())
    level = qualified_level({**decision, "split": confirmation["split"]})
    if (
        any(m["dataset"] != DATASET for m in (prep, discovery, confirmation))
        or prep["split"] != "discovery"
        or discovery["split"] != "discovery"
        or discovery["level"] != level
        or discovery["preparedSha256"] != digest
        or len({m["behaviorDesignSha256"] for m in (prep, discovery, confirmation)}) != 1
    ):
        raise ValueError("native comparison requires matching discovery and confirmation locks")
    rows = list(jsonl(args.prepared / "cohort.jsonl"))
    comparisons = [p for m in MODEL_ORDER for p in native_pair_inventory(rows, m, level)]
    if not comparisons:
        raise ValueError("no controlled native comparisons")
    args.output.mkdir(exist_ok=False, parents=True)
    _write_jsonl(args.output / "counterfactuals.jsonl", comparisons)
    counts = Counter((p["model"], p["variable"], p["same_sequence_shape"]) for p in comparisons)
    write_json(
        args.output / "summary.json",
        [
            {"model": model, "variable": var, "same_shape": same, "rows": n}
            for (model, var, same), n in sorted(counts.items())
        ],
    )
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": "discovery",
            "level": level,
            "preparedSha256": digest,
            "discoveryLockSha256": discovery_sha,
            "confirmationLockSha256": confirmation_sha,
        },
        ["counterfactuals.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
