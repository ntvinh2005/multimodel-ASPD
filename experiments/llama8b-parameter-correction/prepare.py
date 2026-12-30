"""Extract a compact, verified bundle of static correction and control directions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from correction import (RUN, SNAPSHOT, digest, difference, factor_inventory, group_sites,
                        random_direction, read, stable_seed, take_factors)
from freeze import plan

HERE = Path(__file__).resolve().parent


def key(arm, profile, site, part):
    return "::".join((arm, profile, site, part))


def build(project, out, lock):
    record = read(lock)
    if record != plan():
        raise ValueError("Lock differs from the registered pre-outcome protocol")
    profiles = record["profiles"]
    controls = record["component_controls"]
    by_profile = {name: group_sites(nodes) for name, nodes in profiles.items()}
    requested = defaultdict(set)
    for scope in (*by_profile.values(), *controls.values()):
        for site, ids in scope.items():
            requested[site].update(ids)
    run = project / RUN
    run_weights = read(run / "run/effective-weights.json")["models"]
    model_weights = {owner: record["models"][owner]["effective_bf16_sha256"]
                     for owner in ("base", "finance")}
    if run_weights != model_weights:
        raise ValueError("Checkpoint and native discovery effective weights disagree")
    inventory = factor_inventory(run)
    directions = {}
    results = {name: {} for name in profiles}
    payloads = {}
    component_norms = {}
    for site, ids in sorted(requested.items()):
        indices = sorted(ids)
        factors, files = take_factors(inventory, site, indices)
        payloads.update(files)
        positions = {value: offset for offset, value in enumerate(indices)}
        for profile, scope in by_profile.items():
            if site not in scope:
                continue
            chosen = scope[site]
            comparison = controls[profile][site]
            guided = difference(factors, [positions[i] for i in chosen])
            comp = difference(factors, [positions[i] for i in comparison])
            random, geometry = random_direction(guided, stable_seed("random", profile, site))
            comp_norm = float(comp.spectrum().norm())
            if not comp_norm:
                raise ValueError(f"Zero component-control norm for {profile}/{site}")
            comp = comp.scale(geometry["frobenius"] / comp_norm)
            selected = {"guided": guided, "random": random, "component": comp}
            for arm, direction in selected.items():
                directions[key(arm, profile, site, "U")] = direction.u
                directions[key(arm, profile, site, "V")] = direction.v
            for component in chosen:
                if (site, component) not in component_norms:
                    term = difference(factors, [positions[component]])
                    component_norms[site, component] = float(term.spectrum().norm())
            results[profile][site] = {"components": chosen, "control_components": comparison,
                                      "shape": list(guided.shape), **geometry,
                                      "component_norms": {str(c): component_norms[site, c] for c in chosen},
                                      "raw_component_control_norm": comp_norm,
                                      "directions_sha256": {a: d.sha256() for a, d in selected.items()}}
        print("Verified", site, len(indices), "component IDs", flush=True)
    out.mkdir(exist_ok=False)
    bundle = out / "directions.safetensors"
    save_file(directions, bundle)
    receipt = {
        "schema": 1, "protocol_sha256": digest(lock), "training_job": "56630129",
        "snapshot_sha256": SNAPSHOT, "discovery_effective_bf16": run_weights,
        "factor_payloads_sha256": payloads, "compact_bundle_sha256": digest(bundle),
        "alpha_grid": record["alphas"], "directions": results,
    }
    (out / "DIRECTIONS.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock", type=Path, default=HERE / "PROTOCOL.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    build(args.project, args.output, args.lock)
