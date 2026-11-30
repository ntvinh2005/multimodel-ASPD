"""Measure model-local, discovery-only representation contrasts at sealed locations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap

T1_CONTRASTS = {
    "end": ("implicit_month", "explicit_base", "explicit_end_edit"),
    "start": ("implicit_month", "explicit_base", "explicit_start_edit"),
    "duration": ("implicit_month", "same_duration_elsewhere", "explicit_start_edit"),
    "interval_location_at_matched_duration": (
        "implicit_month",
        "explicit_base",
        "same_duration_elsewhere",
    ),
}
T2_CONTRASTS = {
    "same_offset_or_same_reference": (
        "relative-base",
        "relative-reference_only",
        "relative-offset_only",
    ),
    "same_magnitude_and_target_under_direction_change": (
        "relative-base",
        "relative-equivalent_target",
        "relative-offset_only",
    ),
    "target_relative_to_absolute": ("relative-base", "absolute-base", "absolute-offset_only"),
    "target_absolute_to_relative": ("absolute-base", "relative-base", "relative-offset_only"),
    "target_under_operand_rewording": (
        "relative-base",
        "relative-equivalent_target",
        "relative-offset_only",
    ),
}


def unit_state(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(norm == 0):
        raise ValueError("a location must contain finite, nonzero states per layer")
    return x / norm


def indexed_states(locations, states, experiment):
    by_family = defaultdict(dict)
    for row, state in zip(locations, states, strict=True):
        if row["role"] not in ("completed_source", "query", "reference", "offset", "direction"):
            continue
        meta = row["metadata"]
        fmt = meta.get("format")
        if fmt not in ("words", "iso"):
            continue
        if experiment.startswith("t1-"):
            role = row["variant"].removesuffix(f"-{fmt}")
        else:
            role = f"{meta.get('form')}-{meta.get('cell')}"
        key = (row["role"], role, fmt)
        item = (row, unit_state(state))
        previous = by_family[row["family"]].setdefault(key, item)
        if previous is not item and not np.array_equal(previous[1], item[1]):
            raise ValueError("identical literal prompt produced conflicting state vectors")
    return by_family


def analyze(locs, states, experiment):
    indexed = indexed_states(locs, states, experiment)
    contrasts = T1_CONTRASTS if experiment.startswith("t1-") else T2_CONTRASTS
    items = []
    for name, (query, positive, negative) in contrasts.items():
        for position in ("completed_source", "query", "reference", "offset", "direction"):
            for fmt, other in (("words", "iso"), ("iso", "words")):
                deltas = {}
                for family, lookup in indexed.items():
                    keys = (
                        (position, query, fmt),
                        (position, positive, other),
                        (position, negative, other),
                    )
                    if not all(key in lookup for key in keys):
                        continue
                    (_, q), (_, p), (_, n) = (lookup[key] for key in keys)
                    deltas[family] = np.sum(q * (p - n), axis=-1)
                if not deltas:
                    continue
                profiles = [
                    paired_bootstrap((family, float(d[layer])) for family, d in deltas.items())
                    for layer in range(states.shape[1])
                ]
                items.append(
                    {
                        "contrast": name,
                        "location": position,
                        "recipient_format": fmt,
                        "comparator_format": other,
                        "layers": profiles,
                    }
                )
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.localization
    metadata, digest = sealed(root)
    locs = list(jsonl(root / "locations.jsonl"))
    if metadata["split"] != "discovery" or any(x["heldout_fit_allowed"] for x in locs):
        raise ValueError("exploratory contrasts require discovery data only")
    with np.load(root / "states.npz", allow_pickle=False) as archive:
        contrasts = analyze(locs, archive["states"], metadata["dataset"])
    write_json(
        args.output,
        {
            "model": metadata["model"],
            "dataset": metadata["dataset"],
            "localization_sha256": digest,
            "metric": "cosine advantage",
            "contrasts": contrasts,
        },
    )


if __name__ == "__main__":
    main()
