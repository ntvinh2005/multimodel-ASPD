"""Summarize four-owner trajectories on matched training and validation pools."""

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean

from aspd.multimodel.v3.delta_aspd import DELTA_ENERGY_FLOOR
from aspd.multimodel.v3.llama_four import ORDER

from .firing import aggregate_firings
from .journal import scan_records


def read_owner_events(path, *, run_id, attempts):
    events, checkpoints, issues = {}, [], []
    if not path.is_file():
        return events, checkpoints, issues
    with path.open("rb") as stream:
        records = scan_records(stream, path)
        while True:
            try:
                row = next(records)
            except StopIteration as done:
                if done.value is not None:
                    issues.append(
                        {"file": path.name, "partial_final_record_at_byte": done.value[0]}
                    )
                break
            event = row["event"]
            attempt = row.get("attempt_id")
            if attempts is not None and (row.get("run_id") != run_id or attempt not in attempts):
                raise ValueError(f"Unknown evidence attempt in {path}")
            if event in ("update", "validation"):
                key = (attempt, event, row["stage"], row["update"])
                if key in events and attempts is not None:
                    raise ValueError(f"Duplicate event within attempt {attempt} in {path}")
                events[key] = row
            elif event == "verified_checkpoint":
                checkpoints.append(row)
    return events, checkpoints, issues


def active_attempts(root):
    paths = sorted((root / "attempts").glob("*.json"))
    if not paths:
        return None, None, {}, {}
    run_id = json.loads((root / "run.json").read_text())["run_id"]
    attempts = {}
    previous = 0
    for path in paths:
        attempt = json.loads(path.read_text())
        label = attempt["attempt_id"]
        if (
            attempt["run_id"] != run_id
            or label in attempts
            or attempt["sequence"] <= previous
            or attempt["command"] not in ("train", "calibrate", "evaluate")
        ):
            raise ValueError("Invalid run attempt manifest")
        attempts[label] = attempt
        previous = attempt["sequence"]
    head = next(
        (
            attempt
            for attempt in reversed(tuple(attempts.values()))
            if attempt["command"] == "train"
        ),
        None,
    )
    lineage = {}
    limit = None
    while head is not None:
        lineage[head["attempt_id"]] = limit
        source = head["resumed_from"]
        if source is None:
            break
        if source["run_id"] != run_id or source["attempt_id"] not in attempts:
            raise ValueError("Resume checkpoint is outside the run lineage")
        parent = attempts[source["attempt_id"]]
        if parent["sequence"] >= head["sequence"] or parent["command"] != "train":
            raise ValueError("Resume checkpoint must predate its training attempt")
        if limit is None or source["update"] <= limit["update"]:
            limit = source
        head = parent
    return (
        run_id,
        attempts,
        lineage,
        {label: attempt for label, attempt in attempts.items() if attempt["command"] == "evaluate"},
    )


def on_lineage(lineage, attempt, stage, update):
    if attempt not in lineage:
        return False
    stop = lineage[attempt]
    return stop is None or (update, stage) <= (stop["update"], stop["stage"])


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
    component_energy = sum(
        row.get("target_component_energy", 0) + row.get("reference_component_energy", 0)
        for row in rows
    )
    return {
        "relative_squared_error": terms["error"] / native if resolved else None,
        "cosine_similarity": max(-1.0, min(1.0, terms["dot"] / sqrt(native * prediction)))
        if resolved and prediction > DELTA_ENERGY_FLOOR
        else None,
        "squared_error": terms["error"],
        "native_energy": native,
        "prediction_energy": prediction,
        "reconstructed_difference_to_owner_energy": prediction / component_energy
        if component_energy > 0
        else None,
    }


def summarize_reconstruction(rows):
    terms = {
        k: sum(x[k] for x in rows)
        for k in (
            "residual_squared",
            "native_energy",
            "prediction_energy",
            "dot",
            "centered_native_energy",
        )
    }
    actual, predicted = terms["native_energy"], terms["prediction_energy"]
    return {
        **terms,
        "energy_weighted_fvu": terms["residual_squared"] / terms["centered_native_energy"]
        if terms["centered_native_energy"] > 0
        else None,
        "cosine": max(-1.0, min(1.0, terms["dot"] / sqrt(actual * predicted)))
        if actual and predicted
        else None,
    }


def owner_metrics(pools, model):
    activation = defaultdict(list)
    for label, values in collected(pools, "activation/").items():
        activation[label.split("/", 1)[0]].extend(values)
    matrices = collected(pools, f"internal/{model}.")
    summary = {
        "activation_fvu_by_bank": {key: fmean(values) for key, values in activation.items()},
        "internal_fvu_by_matrix": {key: fmean(values) for key, values in matrices.items()},
        "activation_fvu_by_layer": {
            key: fmean(values) for key, values in collected(pools, "activation/").items()
        },
        "factor_gradient_by_matrix": collected(pools, f"factor_gradient/{model}."),
        "heldout_uab_by_bank": {
            bank: [pool[bank] for pool in pools if bank in pool]
            for bank in ("pre", "mid")
            if any(bank in pool for pool in pools)
        },
        "sampled_latent_spectrum": collected(pools, "latent_spectrum/"),
        "sampled_normalized_logit_spectrum": collected(pools, "logit_spectrum/"),
        "sampled_raw_logit_spectrum": collected(pools, "raw_logit_spectrum/"),
        "sampled_native_delta_action_spectrum": collected(pools, "delta_action_spectrum/"),
        "internal_energy_by_matrix": collected(pools, f"internal_energy/{model}."),
        "heldout_coactivation": collected(pools, "coactivation/"),
    }
    for label, prefix in (
        ("activation", "activation_energy/"),
        ("internal", f"internal_energy/{model}."),
    ):
        summaries = {
            key: summarize_reconstruction(values)
            for key, values in collected(pools, prefix).items()
        }
        if summaries:
            summary[f"{label}_energy_weighted"] = summaries
    summary["worst_internal_fvu_matrices"] = sorted(
        summary["internal_fvu_by_matrix"], key=summary["internal_fvu_by_matrix"].get, reverse=True
    )[:5]
    diagnostics = [pool["behavior_replay"] for pool in pools if "behavior_replay" in pool]
    if diagnostics:
        summary["fixed_support_behavioral_contrasts"] = diagnostics
    replays = [pool["native_replay"] for pool in pools if "native_replay" in pool]
    if replays:
        samples = [row for receipt in replays for row in receipt["anchors"]]
        summary["native_replay"] = {
            "scope": replays[0]["scope"],
            "measured_anchors": len(samples),
            "pools": replays,
            "mean_kl_native_to_replayed": fmean(row["kl_native_to_replayed"] for row in samples),
            "top_token_agreement": fmean(row["top_token_agreement"] for row in samples),
        }
    if model != ORDER[0] and (rows := collected(pools, "full_dictionary_delta/")):

        def reduction(matrices):
            resolved = {
                key: value
                for key, pool_rows in matrices.items()
                if (value := summarize_delta(pool_rows))["relative_squared_error"] is not None
            }
            values = list(resolved.values())
            # Keep raw energy/error for all matrices in the individual records.
            error = sum(row["squared_error"] for row in values)
            energy = sum(row["native_energy"] for row in values)
            resolved_rows = [row for key in resolved for row in matrices[key]]
            return {
                "full_dictionary_delta_nse": error / energy if energy > 0 else None,
                "macro_full_dictionary_delta_nse": (
                    fmean(value["relative_squared_error"] for value in values) if values else None
                ),
                "native_energy": energy,
                "resolved_matrices": len(values),
                "unresolved_matrices": len(matrices) - len(values),
                "cosine_similarity": summarize_delta(resolved_rows)["cosine_similarity"]
                if resolved_rows
                else None,
            }

        summary["full_dictionary_delta"] = reduction(rows)
        summary["full_dictionary_delta_by_matrix"] = {}
        for key, values in rows.items():
            terms = summarize_delta(values)
            terms["full_dictionary_delta_nse"] = terms.pop("relative_squared_error")
            terms.pop("reconstructed_difference_to_owner_energy")
            summary["full_dictionary_delta_by_matrix"][key] = terms
        for field, group in (
            ("layer", lambda key: key.rsplit(".", 1)[0]),
            ("projection", lambda key: key.rsplit(".", 1)[-1]),
            ("bank", lambda key: "pre" if key.rsplit(".", 1)[-1] in {"q", "k", "v"} else "mid"),
        ):
            grouped = defaultdict(dict)
            for key, values in rows.items():
                grouped[group(key)][key] = values
            summary[f"full_dictionary_delta_by_{field}"] = {
                key: reduction(matrices) for key, matrices in grouped.items()
            }
    elif model != ORDER[0] and (rows := collected(pools, "delta/")):
        summary["delta_reconstruction"] = summarize_delta(
            [row for values in rows.values() for row in values]
        )
        summary["delta_by_matrix"] = {key: summarize_delta(values) for key, values in rows.items()}
        resolved = [
            (key, value["relative_squared_error"])
            for key, value in summary["delta_by_matrix"].items()
            if value["relative_squared_error"] is not None
        ]
        summary["delta_macro_relative_squared_error"] = (
            fmean(value for _, value in resolved) if resolved else None
        )
        summary["worst_delta_matrices"] = sorted(resolved, key=lambda row: (-row[1], row[0]))[:5]
        for field, group in (
            ("delta_by_projection", lambda key: key.rsplit(".", 1)[-1]),
            (
                "delta_by_bank",
                lambda key: "pre" if key.rsplit(".", 1)[-1] in {"q", "k", "v"} else "mid",
            ),
        ):
            groups = defaultdict(list)
            for key, values in rows.items():
                groups[group(key)].extend(values)
            summary[field] = {key: summarize_delta(values) for key, values in groups.items()}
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


def firing_health(pools):
    return {bank: aggregate_firings(rows) for bank, rows in collected(pools, "firing/").items()}


def aggregate(run_dir, *, training_window_updates=64):
    if training_window_updates < 1:
        raise ValueError("Training metric window must be positive")
    root = Path(run_dir)
    run_id, attempts, lineage, evaluations = active_attempts(root)
    owners, checkpoints, interruptions = {}, {}, []
    for rank, name in enumerate(ORDER):
        owners[name], saved, issues = read_owner_events(
            root / f"metrics-{rank}.jsonl",
            run_id=run_id,
            attempts=attempts,
        )
        if attempts is not None:
            saved = [
                row
                for row in saved
                if on_lineage(lineage, row["attempt_id"], row["stage"], row["update"])
            ]
        checkpoints[name] = saved[-1] if saved else None
        interruptions.extend(issues)
    if not any(owners.values()) and attempts is None:
        raise ValueError(f"No four-owner run metrics found under {root}")
    trajectories = {"training": [], "validation": [], "evaluations": []}
    incomplete, abandoned = [], 0
    windows = defaultdict(list)
    keys = set().union(*owners.values())
    for key in sorted(
        keys,
        key=lambda row: (
            row[3],
            row[2],
            (attempts or {}).get(row[0], {}).get("sequence", 0),
            row[1],
        ),
    ):
        attempt, event, stage, update = key
        explicit = attempt in evaluations
        if (
            attempts is not None
            and not explicit
            and not on_lineage(lineage, attempt, stage, update)
        ):
            abandoned += 1
            continue
        if explicit:
            checkpoint = evaluations[attempt]["resumed_from"]
            if not on_lineage(
                lineage, checkpoint["attempt_id"], checkpoint["stage"], checkpoint["update"]
            ):
                abandoned += 1
                continue
            if (stage, update) != (checkpoint["stage"], checkpoint["update"]):
                raise ValueError("Explicit evaluation has a different checkpoint position")
        if explicit and event != "validation":
            raise ValueError("Explicit evaluation attempt cannot emit training updates")
        missing = [name for name, rows in owners.items() if key not in rows]
        if missing:
            incomplete.append(
                {
                    "attempt_id": attempt,
                    "event": event,
                    "stage": stage,
                    "update": update,
                    "missing_models": missing,
                }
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
        global_health = firing_health(reference)
        scope = "fixed_validation_set" if event == "validation" else "measured_training_update"
        trajectory = {
            "attempt_id": attempt,
            "stage": stage,
            "update": update,
            "exposures": record.get("exposures"),
            "ordered_anchors_verified": all(digests[0]),
            "ordered_pool_sha256": digests[0],
            "measured_positive_support_sha256": dict(collected(reference, "support_sha256/")),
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
            "shared_gate_health_by_bank": global_health or shared_health(reference),
            "dictionary_population": scope if global_health else None,
            "factor_gradient_probes": diagnostics,
        }
        contrasts = {
            model: owner_metrics["fixed_support_behavioral_contrasts"][0]
            for model, owner_metrics in trajectory["models"].items()
            if "fixed_support_behavioral_contrasts" in owner_metrics
        }
        if contrasts:
            base = contrasts.get(ORDER[0])
            if (
                not base
                or set(contrasts) != set(ORDER)
                or any(row["probe_sha256"] != base["probe_sha256"] for row in contrasts.values())
            ):
                raise ValueError("Checkpoint behavioral replay probes differ across owners")
            trajectory["behavioral_gaps"] = {}
            for model in ORDER[1:]:
                rows = []
                for target, reference in zip(contrasts[model]["rows"], base["rows"], strict=True):
                    if any(target[k] != reference[k] for k in ("id", "family", "kind")):
                        raise ValueError("Checkpoint behavioral contrast row identities differ")
                    gaps = {
                        kind: [m - r for m, r in zip(target[kind], reference[kind], strict=True)]
                        for kind in ("native", "fixed_support_replay")
                    }
                    rows.append(
                        {
                            "id": target["id"],
                            "family": target["family"],
                            "kind": target["kind"],
                            **gaps,
                            "gap_change_token": gaps["fixed_support_replay"][1] - gaps["native"][1],
                        }
                    )
                trajectory["behavioral_gaps"][model] = rows
        if explicit:
            trajectory["checkpoint"] = evaluations[attempt]["resumed_from"]
        elif event == "update" and stage == "B" and "stage_update" in record:
            windows[(record["stage_update"] - 1) // training_window_updates].append(
                (record, reference)
            )
        trajectories[
            "evaluations" if explicit else "training" if event == "update" else "validation"
        ].append(trajectory)

    training_windows = []
    for index, updates in sorted(windows.items()):
        pools = [pool for _, rows in updates for pool in rows]
        health = firing_health(pools)
        training_windows.append(
            {
                "stage_update_start": index * training_window_updates + 1,
                "stage_update_stop": (index + 1) * training_window_updates,
                "observed_updates": len(updates),
                "measured_updates": sum(
                    any("firing/pre" in pool for pool in rows) for _, rows in updates
                ),
                "observed_pools": len(pools),
                "observed_anchors": sum(pool["anchor_count"] for pool in pools),
                "population": "sampled_pools_on_the_active_training_lineage",
                "shared_gate_health_by_bank": health,
            }
        )
    return {
        **trajectories,
        "run_id": run_id,
        "lineage": "checkpoint_bound" if attempts is not None else "legacy_unverified",
        "abandoned_events": abandoned,
        "incomplete_events": incomplete,
        "interrupted_logs": interruptions,
        "latest_checkpoint_by_owner": checkpoints,
        "training_firing_windows": training_windows,
    }
