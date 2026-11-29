"""Freeze Semantic OT supernodes and audit their coverage and retained same-anchor edges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.discovery.semantic_supernodes import Distribution
from aspd.multimodel.discovery.shared_reference_ot import (
    complete_partition,
    dissimilarities,
    top_anchors,
    unit_reference,
)
from aspd.multimodel.posthoc.artifacts import sha256_file

SUPPORT = 8
THRESHOLD = 0.012002102680746701


def distributions(component_table, anchors, coefficients):
    """Use the strongest exact anchor from each independent pair for semantic evidence."""
    result = {}
    for j, component in enumerate(component_table):
        strength = np.abs(coefficients[:, j]) * component["write_norm"]
        per_group = {}
        for i, value in enumerate(strength):
            if value <= 0:
                continue
            group = anchors[i]["group"]
            if group not in per_group or strength[per_group[group]] < value:
                per_group[group] = i
        support = top_anchors(((i, strength[i]) for i in per_group.values()), SUPPORT)
        dist = Distribution(np.asarray([i for i, _ in support]), np.asarray([value for _, value in support])) if support else None
        result[component["id"]] = (dist, len(per_group))
    return result


def read_observations(root):
    manifest, digest = sealed(root)
    if manifest["status"] != "measured":
        raise ValueError("no measured ASPD observations")
    components = json.loads((root / "components.json").read_text())
    anchors = list(jsonl(root / "anchors.jsonl"))
    with np.load(root / "values.npz") as values:
        if (values["component_ids"].tolist() != [x["id"] for x in components]
                or values["anchors"].tolist() != [a["anchor"] for a in anchors]):
            raise ValueError("component and anchor axes are inconsistent")
        dists = distributions(components, anchors, values["coefficient"])
        reference = unit_reference(values["reference"])
    return manifest, digest, components, anchors, dists, reference


def audit_clusters(frozen, dists, refs):
    members = [c for cluster in frozen for c in cluster["members"]]
    keep = {c for c in members if dists[c][1] >= 10}
    count = {c: dists[c][1] for c in members}
    audited = []
    for cluster in frozen:
        eligible = all(c in keep for c in cluster["members"])
        held_d = (dissimilarities([dists[c][0] for c in cluster["members"]], refs) if eligible else None)
        audited.append({**cluster, "heldoutCounts": {c: count[c] for c in cluster["members"]},
                        "heldoutDiameter": float(held_d.max()) if held_d is not None else None})
    retained = {c for k in audited if k["heldoutDiameter"] is not None for c in k["members"]}
    mean = float(np.mean([count[c] for c in retained])) if retained else None
    return audited, mean


def graph_membership(root, clusters):
    membership = {c: row["id"] for row in clusters for c in row["members"]}
    for graph in jsonl(root / "taylor.jsonl"):
        for model, measures in graph["models"].items():
            for target in measures:
                dst = target["component"]["id"]
                for parent in target["parents"]:
                    src = parent["component"]["id"]
                    if src in membership and dst in membership:
                        yield {**{k: graph[k] for k in ("anchor", "id", "group", "field", "format", "point", "pool")},
                               "model": model, "source": src, "target": dst,
                               "source_supernode": membership[src], "target_supernode": membership[dst],
                               "E": parent["E"], "w": parent["w"], "parent_rank": parent["rank"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    source, digest, table, anchors, dists, reference = read_observations(args.components)
    if args.frozen:
        plan, frozen_sha = sealed(args.frozen)
        if (source["split"] != "heldout" or plan["split"] != "discovery"
                or source["patchDiscoverySha256"] != plan["patchDiscoverySha256"]
                or source["preparedSha256"] != plan["preparedSha256"]):
            raise ValueError("confirmation requires the exact frozen partition")
        membership = json.loads((args.frozen / "supernodes.json").read_text())["clusters"]
        clusters, coverage = audit_clusters(membership, dists, reference)
        order, distance = [], None
    else:
        if source["split"] != "discovery":
            raise ValueError("cluster selection is discovery-only")
        order = [c["id"] for c in table if dists[c["id"]][1] >= SUPPORT]
        distance = dissimilarities([dists[c][0] for c in order], reference)
        groups = complete_partition(distance, THRESHOLD)[1] if len(order) > 1 else ([[0]] if order else [])
        clusters = [{"id": f"format-{i:03d}", "members": [order[j] for j in g],
                     "discoveryDiameter": float(distance[np.ix_(g, g)].max())} for i, g in enumerate(groups)]
        frozen_sha, coverage = None, None

    args.output.mkdir(exist_ok=False)
    summaries = {"clusters": clusters, "componentOrder": order,
        "discoveryDistance": distance.tolist() if distance is not None else None,
        "heldoutMeanIndependentGroups": coverage,
        "heldoutCoverageQualified": coverage is not None and coverage >= 20,
        "counts": {c: n for c, (_, n) in dists.items()},
        "supports": {c: [{"anchor": anchors[i]["anchor"], "mass": float(p)} for i, p in zip(d.anchors, d.mass, strict=True)]
                     for c, (d, _) in dists.items() if d is not None},
        "threshold": THRESHOLD, "support": SUPPORT}
    (args.output / "supernodes.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    _write_jsonl(args.output / "internal_taylor.jsonl", list(graph_membership(args.components, clusters)))
    seal(args.output, {"dataset": source["dataset"], "split": source["split"],
        "patchDiscoverySha256": source["patchDiscoverySha256"], "preparedSha256": source["preparedSha256"],
        "componentObservationSha256": digest, "frozenPartitionSha256": frozen_sha,
        "clusteringSourceSha256": sha256_file(Path(__file__))},
        ["supernodes.json", "internal_taylor.jsonl"])


if __name__ == "__main__":
    main()
