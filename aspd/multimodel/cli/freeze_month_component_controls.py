"""Freeze active same-matrix controls using only sealed Experiment B discovery support."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.cli.trace_month_component import FORMATS, MATRICES, TARGETS
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json

MIN_BETA = 0.07
MIN_DISCOVERY_FAMILIES = 3
MIN_CONFIRMATION_FAMILIES = 12


def eligible_controls(profiles, beta, source):
    supported = [r for r in profiles if source in r["mid_ids"] and 27 in r["mid_ids"]]
    groups = defaultdict(set)
    cases = defaultdict(int)
    for row in supported:
        for i in row["mid_ids"]:
            if i in TARGETS.values() or beta[i] <= MIN_BETA:
                continue
            groups[i].add(row["group"])
            cases[i] += 1
    ordered = sorted(
        groups, key=lambda i: (-len(groups[i]), -cases[i], abs(math.log(beta[i] / beta[source])), i)
    )
    return [
        {"id": i, "cases": cases[i], "families": len(groups[i]), "beta": float(beta[i])}
        for i in ordered
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--discovery", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scope", choices=("full", "local-written-restoration"), default="full")
    args = p.parse_args()
    _, ref = read_contract(args.config)
    manifest, digest = sealed(args.discovery)
    if (
        manifest["split"] != "discovery"
        or manifest["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
    ):
        raise ValueError("control nomination requires the discovery split at the frozen checkpoint")
    catalog, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    rows = list(jsonl(args.discovery / "profiles.jsonl"))
    plan = json.loads((args.discovery / "plan.json").read_text())
    support = {}
    for fmt in FORMATS:
        relevant = [r for r in rows if r["format"] == fmt and r["role"] == "date"]
        support[fmt] = {}
        for part, matrix in MATRICES.items():
            if part == "down":
                continue
            beta = catalog[matrix].beta
            controls = eligible_controls(relevant, beta, TARGETS[part])
            qualified = [c for c in controls if c["families"] >= MIN_DISCOVERY_FAMILIES]
            measured = plan["controls"][fmt][part]
            selected = next((c for c in qualified if c["id"] == measured), None)
            if selected is None and qualified:
                selected = qualified[0]
            plan["controls"][fmt][part] = selected["id"] if selected is not None else None
            support[fmt][part] = controls
    plan["control_selection"] = {
        "epoch": "before any heldout evaluation",
        "selection": "same matrix, beta > .07, retain the measured prior norm-calibrated match if it qualifies; otherwise rank independent joint-support families, cases, beta and stable id",
        "min_discovery_families": MIN_DISCOVERY_FAMILIES,
        "min_confirmation_families": MIN_CONFIRMATION_FAMILIES,
        "norm_matching": "normalize learned removal direction to target rank-one write norm in each active case",
        "noise": "10 times the same-case numerical floor and at least 90 percent resolved for corridor claims",
        "paired_intervals": "pointwise matched-family 95 percent bootstrap, compare each available control directly",
        "missing": "an inactive or underpowered learned control leaves specificity unresolved",
    }
    plan["scope"] = args.scope
    if args.scope == "local-written-restoration":
        plan["frozen_targets"] = {
            "independent_confirm_families": 24,
            "local": [
                {
                    "format": "day_first",
                    "parent": "gemma.L14.mlp_gate/7417",
                    "receiver": "gemma.L14.mlp_down/27",
                },
                {
                    "format": "day_first",
                    "parent": "gemma.L14.mlp_up/27",
                    "receiver": "gemma.L14.mlp_down/27",
                },
                {
                    "format": "iso",
                    "parent": "gemma.L14.mlp_up/27",
                    "receiver": "gemma.L14.mlp_down/27",
                },
            ],
            "local_sign": "positive normalized receiving coefficient, patched minus clean",
            "local_criteria": "positive signed effect; paired magnitude advantage over matched active same-matrix and random norm controls",
            "written_restoration": {
                "layer": 19,
                "operator": "native_mlp",
                "format": "day_first",
                "sign": "positive attenuation of donor-directed message and MLP effects",
                "criteria": "paired positive restoration attenuation with attenuation contrasts for learned and random strength-matched source perturbations; message resolution measured separately",
            },
            "independent_unit": "family mean; pointwise matched-family 95 percent bootstrap, each lower bound above zero; minimum 12 eligible families",
        }
    args.output.mkdir()
    write_json(args.output / "plan.json", plan)
    write_json(args.output / "candidate-control-support.json", support)
    seal(
        args.output,
        {
            "split": "discovery",
            "prepared_sha": manifest["prepared_sha"],
            "checkpointSha256": manifest["checkpointSha256"],
            "source_discovery_sha": digest,
            "driver_sha": sha256_file(Path(__file__)),
        },
        ["plan.json", "candidate-control-support.json"],
    )


if __name__ == "__main__":
    main()
