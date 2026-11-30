"""Reconstruct Experiment A's archived same-anchor paths and exact source effects."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from aspd.multimodel.cli.evaluate_temporal_format import seal
from aspd.multimodel.cli.measure_temporal_context_roles import CIRCUITS
from aspd.multimodel.cli.summarize_temporal_context_roles import summary
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json

ROLES = ("role_calendar", "role_warehouse")


def inspect(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if sha256_file(root / name) != sha:
            raise ValueError(f"archived Experiment A file differs: {name}")

    def records(name):
        with (root / name).open() as handle:
            yield from csv.DictReader(handle)

    contributions, prefixes = {}, {}
    for r in records("source_contributions.csv"):
        if r["split"] != "heldout" or r["condition"] not in ROLES:
            continue
        pair = (r["model"], r["component"], r["group"])
        contributions.setdefault(pair, {})[r["condition"]] = r
        prefixes[r["model"], r["anchor"]] = r["causal_prefix"]
    profile = defaultdict(lambda: defaultdict(list))
    for (m, c, g), pair in contributions.items():
        if c not in CIRCUITS[m] or set(pair) != set(ROLES):
            continue
        a, b = [pair[role] for role in ROLES]
        for f in ("gate_active", "shared_continuous_gate", "coefficient_e", "normalized_contribution"):
            profile[m, c, f][g].append(float(a[f]) - float(b[f]))

    edges, targets = defaultdict(dict), set()
    for r in records("taylor_targets.csv"):
        if r["split"] == "heldout" and r["point"] == "source" and r["condition"] in ROLES:
            targets.add((r["model"], r["anchor"], r["target_component"]))
    for r in records("taylor_edges.csv"):
        if r["split"] != "heldout" or r["point"] != "source" or r["condition"] not in ROLES:
            continue
        key = (r["source_component"], r["target_component"])
        edges[r["model"], r["anchor"]][key] = r
    paths, eligible = [], defaultdict(set)
    for (model, anchor), ordered in edges.items():
        _, first, down, tail, *alt = CIRCUITS[model]
        for head in (first, *alt):
            if (model, anchor, down) not in targets or (model, anchor, tail) not in targets:
                continue
            sample = next(iter(ordered.values()))
            role = sample["condition"]
            eligible[model, head, role].add(sample["group"])
            one, two = ordered.get((head, down)), ordered.get((down, tail))
            if one is None or two is None:
                continue
            witness = {k: one[k] for k in ("model", "group", "example", "condition", "anchor",
                                            "native_position", "native_token_id", "pool")}
            paths.append({
                **witness, "prefix": prefixes.get((model, anchor)), "components": [head, down, tail],
                "edges": [
                    {"source": a["source_component"], "target": a["target_component"],
                     "E": float(a["taylor_E"]), "w": float(a["taylor_w"]), "rank": int(a["parent_rank"])}
                    for a in (one, two)
                ],
            })

    exact, exact_prefixes = defaultdict(lambda: defaultdict(list)), defaultdict(set)
    for r in records("source_exact_seed_responses.csv"):
        if r["status"] != "measured" or r["condition"] not in ROLES or r["circuit"] != "role-output-7419":
            continue
        m, g, target = r["model"], r["group"], r["readout_component"]
        source = CIRCUITS[m][0]
        if target not in CIRCUITS[m] or r["patched_components"] != source:
            continue
        for signal in ("exact_delta_e", "exact_w"):
            key = (m, source, target, r["condition"], signal)
            exact[key][g].append(float(r[signal]))
            exact_prefixes[key].add(prefixes.get((m, r["anchor"]), r["anchor"]))
    output = {
        "profiles": [{"model": m, "component": c, "measure": f, **summary(g, 82117, 2000)}
                     for (m, c, f), g in sorted(profile.items())],
        "paths": paths,
        "path_coverage": [
            {"model": m, "head": h, "condition": role, "eligible_families": len(groups),
             "witness_families": len({p["group"] for p in paths if p["model"] == m
                                      and p["components"][0] == h and p["condition"] == role})}
            for (m, h, role), groups in sorted(eligible.items())
        ],
        "o_only_total_removal": [
            {"model": m, "source": o, "receiver": a, "condition": r, "measure": f,
             "distinct_prefixes": len(exact_prefixes[m, o, a, r, f]),
             "nonzero_families": sum(any(v != 0 for v in values) for values in g.values()),
             **summary(g, 82117, 2000)}
            for (m, o, a, r, f), g in sorted(exact.items())
        ],
    }
    return manifest, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, results = inspect(args.archive)
    args.output.mkdir()
    write_json(args.output / "archive-audit.json", results)
    seal(
        args.output,
        {"archivedManifestSha256": sha256_file(args.archive / "manifest.json"),
         "checkpointSha256": source["checkpoint"], "sourceManifests": source},
        ("archive-audit.json",),
    )
    print(json.dumps({k: len(v) for k, v in results.items()}))


if __name__ == "__main__":
    main()
