"""Summarize four-owner trajectories on matched training and validation pools."""

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean

from aspd.multimodel.v3.delta_aspd import DELTA_ENERGY_FLOOR
from aspd.multimodel.v3.llama_four import ORDER


def read_owner_events(path):
    events, checkpoint = {}, None
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    # A training process may be appending the final record as we read it.
                    break
                row = json.loads(line)
                if row["event"] in ("update", "validation"):
                    events[row["event"], row["stage"], row["update"]] = row
                elif row["event"] == "verified_checkpoint":
                    checkpoint = row
    return events, checkpoint


def collected(pools, prefix):
    values = defaultdict(list)
    for pool in pools:
        for name, value in pool.items():
            if name.startswith(prefix):
                values[name.removeprefix(prefix)].append(value)
    return values


def summarize_delta(rows):
    if not rows:
        return None
    terms = {
        key: sum(row[key] for row in rows)
        for key in ("error", "native_energy", "prediction_energy", "dot")
    }
    native, prediction = terms["native_energy"], terms["prediction_energy"]
    resolved = native > DELTA_ENERGY_FLOOR
    return {
        "relative_squared_error": terms["error"] / native if resolved else None,
        "cosine_similarity": max(-1.0, min(1.0, terms["dot"] / sqrt(native * prediction)))
        if resolved and prediction > DELTA_ENERGY_FLOOR
        else None,
        "squared_error": terms["error"],
        "native_energy": native,
        "prediction_energy": prediction,
    }


def owner_metrics(pools, model):
    activation = defaultdict(list)
    for label, values in collected(pools, "activation/").items():
        activation[label.split("/", 1)[0]].extend(values)
    matrices = collected(pools, f"internal/{model}.")
    summary = {
        "activation_fvu_by_bank": {key: fmean(values) for key, values in activation.items()},
        "internal_fvu_by_matrix": {key: fmean(values) for key, values in matrices.items()},
    }
    if model != ORDER[0]:
        rows = collected(pools, "delta/")
        summary["delta_reconstruction"] = summarize_delta(
            [row for values in rows.values() for row in values]
        )
        summary["delta_by_matrix"] = {key: summarize_delta(values) for key, values in rows.items()}
    return summary


def shared_health(pools):
    health = {}
    for bank, observations in collected(pools, "health/").items():
        health[bank] = {}
        for partition in ("all", "shared", "delta"):
            health[bank][partition] = {
                key: fmean(row[partition][key] for row in observations)
                for key in ("effective_size", "top_10pct_share", "fired_fraction", "dead_fraction")
            }
    return health


def aggregate(run_dir):
    root = Path(run_dir)
    owners, checkpoints = {}, {}
    for rank, name in enumerate(ORDER):
        owners[name], checkpoints[name] = read_owner_events(root / f"metrics-{rank}.jsonl")
    if not any(owners.values()):
        raise ValueError(f"No four-owner run metrics found under {root}")
    trajectories = {"training": [], "validation": []}
    incomplete = []
    for key in sorted(set().union(*owners.values()), key=lambda row: (row[2], row[1], row[0])):
        event, stage, update = key
        missing = [name for name, rows in owners.items() if key not in rows]
        if missing:
            incomplete.append(
                {"event": event, "stage": stage, "update": update, "missing_models": missing}
            )
            continue
        record = owners[ORDER[0]][key]
        pools = {name: rows[key]["pools"] for name, rows in owners.items()}
        digests = [
            tuple(pool.get("ordered_anchor_sha256") for pool in rows) for rows in pools.values()
        ]
        if not digests[0] or any(value != digests[0] for value in digests[1:]):
            raise ValueError(f"Run has mismatched ordered anchor pools at {key}")
        if event == "update" and any(
            owners[name][key]["exposures"] != record["exposures"] for name in ORDER[1:]
        ):
            raise ValueError(f"Run has mismatched exposure counters at {key}")
        reference = pools[ORDER[0]]
        diagnostics = [
            pool["factor_gradient_probe"] for pool in reference if "factor_gradient_probe" in pool
        ]
        trajectory = {
            "stage": stage,
            "update": update,
            "exposures": record.get("exposures"),
            "ordered_anchors_verified": all(digests[0]),
            "global_mean_over_pools": {
                name: fmean(pool[name] for pool in reference if name in pool)
                for name in (
                    "dense_objective",
                    "activation_fvu",
                    "internal_fvu",
                    "delta_loss",
                    "auxk",
                    "total",
                )
                if any(name in pool for pool in reference)
            },
            "models": {name: owner_metrics(rows, name) for name, rows in pools.items()},
            "shared_gate_health_by_bank": shared_health(reference),
            "factor_gradient_probes": diagnostics,
        }
        trajectories["training" if event == "update" else "validation"].append(trajectory)
    return {
        **trajectories,
        "incomplete_events": incomplete,
        "latest_checkpoint_by_owner": checkpoints,
    }
