"""Summarize T1 exploratory Component-C replay without conflating shared support and writes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap


def contrast_components(anchors, components, normalized):
    lookup = {}
    for i, row in enumerate(anchors):
        fmt = row["metadata"].get("format")
        if fmt is None:
            continue
        group = row["variant"].removesuffix("-" + fmt)
        lookup[row["family"], fmt, group] = i
    pairs = []
    for (family, fmt, group), i in sorted(lookup.items()):
        if group != "implicit_month":
            continue
        pairs.append(
            (family, i, lookup[family, fmt, "explicit_base"], lookup[family, fmt, "product_label"])
        )
    output = []
    for j, component in enumerate(components):
        active = len({f for f, i, _, _ in pairs if normalized[i, j] > 0})
        above_explicit = paired_bootstrap(
            (f, normalized[i, j] - normalized[e, j]) for f, i, e, _ in pairs
        )
        above_label = paired_bootstrap(
            (f, normalized[i, j] - normalized[p, j]) for f, i, _, p in pairs
        )
        output.append(
            {
                "component": component["id"],
                "model": component["model"],
                "nonzero_implicit_families": active,
                "implicit_minus_explicit": above_explicit,
                "implicit_minus_product_label": above_label,
                "exploratory_selective": (
                    active >= 6 and above_explicit["ci95"][0] > 0 and above_label["ci95"][0] > 0
                ),
            }
        )
    return output


def analyze(root):
    manifest, digest = sealed(root)
    if (manifest["dataset"], manifest["split"]) != ("t1-implicit-intervals-v2", "discovery"):
        raise ValueError("T1 discovery observation required")
    anchors = list(jsonl(root / "anchors.jsonl"))
    components = list(jsonl(root / "components.jsonl"))
    with np.load(root / "observations.npz", allow_pickle=False) as bundle:
        coefficients = bundle["coefficients"]
        normalized = bundle["normalized"]
    if normalized.shape != coefficients.shape or normalized.shape != (
        len(anchors),
        len(components),
    ):
        raise ValueError("observation dimensions changed")
    conditions = defaultdict(list)
    for i, row in enumerate(anchors):
        fmt = row["metadata"].get("format")
        conditions[row["variant"].removesuffix("-" + fmt) if fmt else row["variant"]].append(i)
    edges = []
    for group, indices in sorted(conditions.items()):
        family = [anchors[i]["family"] for i in indices]
        support = [4089 in anchors[i]["support"]["mid"]["active_gate_ids"] for i in indices]
        refs = []
        for j, c in enumerate(components):
            if not c["seed"]:
                continue
            bank, feature = c["gate"].split("/")
            active = [
                int(feature) in anchors[i]["support"][bank]["active_gate_ids"] for i in indices
            ]
            e = coefficients[indices, j]
            kappa = normalized[indices, j]
            refs.append(
                {
                    "id": c["id"],
                    "active_anchors": sum(active),
                    "active_families": len({f for f, a in zip(family, active, strict=True) if a}),
                    "measured_zero_anchors": int(np.count_nonzero(e == 0)),
                    "contribution": paired_bootstrap(zip(family, kappa, strict=True)),
                    "signed_coefficient": paired_bootstrap(zip(family, e, strict=True)),
                    "active_contribution": paired_bootstrap(
                        (f, v) for f, v, a in zip(family, kappa, active, strict=True) if a
                    ),
                }
            )
        edges.append(
            {
                "condition": group,
                "anchors": len(indices),
                "families": len(set(family)),
                "mid_4089_active_anchors": sum(support),
                "mid_4089_active_families": len(
                    {f for f, a in zip(family, support, strict=True) if a}
                ),
                "seed_components": refs,
            }
        )
    return {
        "dataset": manifest["dataset"],
        "source_sha256": digest,
        "anchors": len(anchors),
        "components": len(components),
        "pools": len({r["pool"] for r in anchors}),
        "conditions": edges,
        "exploratory_component_contrasts": contrast_components(anchors, components, normalized),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, analyze(args.measurements))


if __name__ == "__main__":
    main()
