"""Freeze local single-format edge diagnostics after the shared-edge screen."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.validate_temporal_format_edges import eligible
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import ComponentId


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("discovery", "clusters", "boundaries", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=731027)
    args = parser.parse_args()
    discovery, digest = sealed(args.discovery)
    partition, cluster_sha = sealed(args.clusters)
    plan, _ = sealed(args.boundaries)
    if (discovery["split"] != "discovery" or partition["componentObservationSha256"] != digest
            or plan["discoveryObservationSha256"] != digest):
        raise ValueError("single-format diagnostics require the frozen discovery provenance")
    scales = json.loads((args.boundaries / "clean_scales.json").read_text())
    cohort = {c["id"]: c for c in json.loads((args.discovery / "components.json").read_text())}
    anchors = list(jsonl(args.discovery / "anchors.jsonl"))
    support = {
        c: np.asarray([int(cohort[c]["gate"].split("/")[1]) in a["support"]["mid"]["active_gate_ids"] for a in anchors])
        for c in scales if cohort[c]["gate"].startswith("mid/")
    }
    edges = defaultdict(list)
    for row in jsonl(args.clusters / "internal_taylor.jsonl"):
        key = tuple(row[k] for k in ("model", "field", "point", "source", "target"))
        edges[key].append(row)
    rng = random.Random(args.seed)
    diagnostics = []
    for (m, f, point, u, v), evidence in sorted(edges.items()):
        formats = {r["format"] for r in evidence}
        groups = sorted({r["group"] for r in evidence})
        if len(formats) != 1 or len(groups) < 2 or u not in support or v not in support:
            continue
        source, target = map(ComponentId.from_key, (u, v))
        if not eligible(source, target):
            continue
        mask = [i for i, a in enumerate(anchors)
                if (a["field"], a["point"], a["format"]) == (f, point, next(iter(formats)))]
        if not mask:
            raise ValueError("missing independent format controls")
        candidate_active = support[u][mask] & support[v][mask]
        controls = []
        for a in support.keys() - {u, v}:
            if ComponentId.from_key(a).matrix != source.matrix:
                continue
            for b in support.keys() - {u, v}:
                if ComponentId.from_key(b).matrix == target.matrix:
                    active = support[a][mask] & support[b][mask]
                    if active.any():
                        controls.append((float(np.mean(active != candidate_active)),
                            abs(cohort[a]["beta"] - cohort[u]["beta"]) + abs(cohort[b]["beta"] - cohort[v]["beta"]), a, b))
        close = sorted(controls)[:3]
        control = None
        if close:
            _, _, a, b = rng.choice(close)
            control = {u: a, v: b}
        diagnostics.append({
            "id": f"single-format-{len(diagnostics):03d}", "model": m, "field": f, "point": point,
            "layer": source.matrix.layer, "members": [u, v], "edges": [{"source": u, "target": v}],
            "control": control, "discovery_format": next(iter(formats)), "discovery_groups": groups,
            "purpose": "format-specific diagnostic, outside the shared-circuit shortlist",
        })
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "boundaries.json", diagnostics)
    write_json(args.output / "clean_scales.json", scales)
    seal(args.output, {**{key: plan[key] for key in ("dataset", "preparedSha256", "patchDiscoverySha256",
                       "adapterSha256", "validatorSha256")}, "seed": args.seed, "discoveryObservationSha256": digest,
                       "discoveryClusterSha256": cluster_sha, "plannerSha256": sha256_file(Path(__file__))},
         ["boundaries.json", "clean_scales.json"])


if __name__ == "__main__":
    main()
