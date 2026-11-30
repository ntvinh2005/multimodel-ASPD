"""Recover fixed-position day contrasts and the archived exploratory AB receiver."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

COHORTS = ("balanced-discovery", "active-discovery", "local-confirmation")
A_FILES = ("discovery-components.jsonl.gz", "role-confirmation-components.jsonl.gz")
B_READ = "gemma.L14.mlp_down/27"


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stats(families):
    values = [mean(records) for records in families.values()]
    if not values:
        return {"families": 0, "mean": None, "interval_95": None, "positive_families": 0}
    rng = Random(61036)
    boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(4000))
    return {
        "families": len(values),
        "mean": mean(values),
        "interval_95": [boot[99], boot[3899]],
        "positive_families": sum(value > 0 for value in values),
    }


def ab_corridor(rows, fmt):
    pairs = []
    families = defaultdict(list)
    applicable = [row for row in rows if row["format"] == fmt]
    for row in applicable:
        receiver = row["exploratory_l15_down_7417"]
        if not (row["active"] and receiver["gate_active"]):
            continue
        if receiver["token"] != row["source_positions"][-1]:
            raise ValueError("archived AB receiver was not captured at the marked anchor")
        delta = receiver["remove_e_change"]
        families[row["group"]].append(delta)
        pairs.append(
            {
                "family": row["group"],
                "id": row["id"],
                "source_anchor": row["source_anchor"],
                "native_source_position": receiver["token"],
                "native_source_token_ids": row["source_token_ids"],
                "query_anchor": row["query_anchor"],
                "receiver_clean_coefficient": receiver["clean_e"],
                "receiver_signed_coefficient_change": delta,
                "late_message_l2": row["arms"]["remove"]["message_l2"],
            }
        )
    return {
        "population_rows": len(applicable),
        "coactive_rows": len(pairs),
        "effect": stats(families),
        "witnesses": pairs,
    }


def a_day_pairs(rows):
    positions = {}
    contrasts = defaultdict(list)
    families = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (
            row["position"] != "complete"
            or row["role"] not in ("calendar", "warehouse")
            or row["wording"] != "plain"
            or row["surface"] not in ("day_month", "changed_day")
        ):
            continue
        key = (row["group"], row["component"], row["role"], row["surface"])
        if key in positions:
            raise ValueError(f"duplicate archived A site: {key}")
        positions[key] = row
    for (family, component, role, surface), changed in positions.items():
        if surface != "changed_day":
            continue
        clean = positions.get((family, component, role, "day_month"))
        if not clean or not (clean["active"] and changed["active"]):
            continue
        if (clean["native_token"], clean["token_index"]) != (
            changed["native_token"],
            changed["token_index"],
        ):
            continue
        if clean["anchor"] == changed["anchor"]:
            raise ValueError("different prompt conditions used the identical anchor id")
        delta = changed["signed_normalized"] - clean["signed_normalized"]
        name = f"{component}/{role}"
        families[name][family].append(delta)
        contrasts[name].append(
            {
                "family": family,
                "native_position": clean["token_index"],
                "native_token_id": clean["native_token"],
                "clean_anchor": clean["anchor"],
                "changed_anchor": changed["anchor"],
                "clean_prefix": clean["prefix"],
                "changed_prefix": changed["prefix"],
                "changed_minus_clean_signed_normalized": delta,
            }
        )
    return {
        name: {"effect": stats(families[name]), "witnesses": contrasts[name]}
        for name in sorted(contrasts)
    }


def b_specialization(rows):
    cells = defaultdict(list)
    dates = {}
    for row in rows:
        if row["role"] == "date":
            dates[(row["group"], row["format"], row["label"])] = row
        key = (row["format"], row["role"], row["label"])
        cells[key].append(row)
    paired = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["role"] != "role_code":
            continue
        match = dates.get((row["group"], row["format"], row["label"]))
        if not match or (
            row["source_ids"],
            row["positions"]["month_end"],
        ) != (match["source_ids"], match["positions"]["month_end"]):
            continue
        delta = match["profile"][B_READ]["projection"] - row["profile"][B_READ]["projection"]
        paired[row["format"]][row["group"]].append(delta)
    return {
        "component": B_READ,
        "cells": [
            {
                "format": fmt,
                "role": role,
                "label": label,
                "rows": len(group),
                "families": len({row["group"] for row in group}),
                "active": sum(row["profile"][B_READ]["active"] for row in group),
                "mean_ungated_projection": mean(
                    row["profile"][B_READ]["projection"] for row in group
                ),
                "mean_signed_normalized_contribution": mean(
                    row["profile"][B_READ]["signed_write"] for row in group
                ),
                "native_spans": sorted({tuple(row["source_ids"]) for row in group}),
            }
            for (fmt, role, label), group in sorted(cells.items())
        ],
        "same_native_span_date_minus_code_ungated": {
            fmt: stats(by_group) for fmt, by_group in sorted(paired.items())
        },
    }


def cross_model_ot(ot_path, causal_path):
    archive = json.loads(ot_path.read_text())
    confirmations = json.loads(causal_path.read_text())
    nominations = archive["discovery_matched_role_candidates"]
    coverage = archive["independent_nonzero_groups"]
    matched = []
    for row in confirmations:
        if row["id"] not in nominations or row["id"].startswith("gemma."):
            continue
        matched.append(
            {
                "component": row["id"],
                "format": row["format"],
                "tested": row["tested"],
                "active": row["active"],
                "matched": row["matched"],
                "matched_message_advantage": row["measures_absolute_minus_control"][
                    "message_fraction"
                ]["matched"],
            }
        )
    return {
        "scope": "Historical format-matched discovery. No new cross-model AB interventions.",
        "source_sha256": {p.name: checksum(p) for p in (ot_path, causal_path)},
        "nomination_coverage": {name: coverage[name] for name in nominations},
        "independent_discovery_support": archive["support"],
        "complete_linkage_threshold": archive["threshold"],
        "ordered_candidates": archive["order"],
        "distances": archive["distance"],
        "partition": archive["pilot_partition"],
        "non_gemma_causal_comparisons": matched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-assets", required=True, type=Path)
    parser.add_argument("--b-assets", required=True, type=Path)
    parser.add_argument("--b-ot-assets", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = {
        "scope": {
            "A": "Archived observational pairs, gated and matched on recipient token and index.",
            "AB": "Exploratory L15 receiver under the archived B source-corridor removal.",
            "B": "Descriptive archive profiles by natural support and ungated readout.",
        },
        "inputs": {},
        "a_day": {},
        "ab_corridor": {},
        "b_specialization": {},
    }
    for name in A_FILES:
        path = args.a_assets / name
        results["inputs"][f"A/{name}"] = checksum(path)
        with gzip.open(path, "rt") as file:
            results["a_day"][name] = a_day_pairs(map(json.loads, file))
    for name in COHORTS:
        path = args.b_assets / name / "corridor.jsonl"
        results["inputs"][f"B/{name}/corridor.jsonl"] = checksum(path)
        with path.open() as file:
            rows = list(map(json.loads, file))
        results["ab_corridor"][name] = {fmt: ab_corridor(rows, fmt) for fmt in ("day_first", "iso")}
        profiles_path = args.b_assets / name / "profiles.jsonl"
        results["inputs"][f"B/{name}/profiles.jsonl"] = checksum(profiles_path)
        with profiles_path.open() as file:
            results["b_specialization"][name] = b_specialization(list(map(json.loads, file)))
    if args.b_ot_assets:
        results["archived_ab_cross_model_ot"] = cross_model_ot(
            args.b_ot_assets / "aspd-ot-audit.json",
            args.b_ot_assets / "aspd-confirmation-summary.json",
        )
    with args.output.open("x") as file:
        json.dump(results, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
