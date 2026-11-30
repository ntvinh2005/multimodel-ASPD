"""Recover position-specific role and surface evidence from the sealed Phase 2 runs."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import seal
from aspd.multimodel.cli.measure_temporal_context_roles import MEMBERS
from aspd.multimodel.cli.summarize_temporal_context_roles import summary
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json

CONDITIONS = {
    "role_calendar", "role_warehouse", "role_document", "role_code", "role_surname",
    "number_changed", "month_changed", "field_order_reversed", "month_only",
    "person", "location", "label",
}


def run(raw, archive):
    digest = sha256_file(raw / "manifest.json")
    if (raw / "COMPLETE").read_text().strip() != digest:
        raise ValueError("Phase 2 confirmation result seal differs")
    manifest = json.loads((raw / "manifest.json").read_text())
    archive_manifest = json.loads((archive / "manifest.json").read_text())
    if manifest["checkpointSha256"] != archive_manifest["checkpoint"]:
        raise ValueError("source profiles and confirmation pools have different checkpoints")
    source = archive / "source_contributions.csv"
    if sha256_file(source) != archive_manifest["files"][source.name]:
        raise ValueError("archived source normalization scales changed")
    tables, pools = {}, set()
    with source.open() as handle:
        for r in csv.DictReader(handle):
            if r["split"] == "heldout" and r["condition"] in CONDITIONS:
                pools.add(r["pool"])
                tables[r["component"]] = float(r["write_norm"]) / float(r["output_scale"])
    out = []
    for pool in sorted(pools):
        files = [raw / f"{pool}.{suffix}" for suffix in ("json.gz", "npz")]
        if any(sha256_file(path) != manifest["artifacts"][path.name] for path in files):
            raise ValueError(f"held-out Phase 2 file hash mismatch in {pool}")
        with gzip.open(files[0], "r") as handle:
            payload = json.load(handle)
        with np.load(files[1]) as values:
            coefficients = values["coefficients"]
            anchors = values["anchors"].tolist()
            components = values["components"].tolist()
        indexes = {c: i for i, c in enumerate(components)}
        for ex in payload["examples"]:
            if ex["family"] != "routing" or ex["condition"] not in CONDITIONS:
                continue
            for point in ex["positions"]:
                boundary = point["character_boundary"]
                if anchors[point["row"]] != point["anchor_id"]:
                    raise ValueError("coefficient row no longer matches canonical example")
                matching = [role for role in ("field_one", "source") if role in point["roles"]]
                for position in matching:
                    for model, members in MEMBERS.items():
                        for c in members:
                            if c.key not in indexes or c.key not in tables:
                                continue
                            site = point[c.gate.site]
                            active = c.feature in site["active_gate_ids"]
                            continuous = (site["values"][site["active_gate_ids"].index(c.feature)] if active else 0)
                            e = float(coefficients[point["row"], indexes[c.key]])
                            if not active and e:
                                raise ValueError("inactive coefficient should be zero")
                            coordinate = point["native"][model]
                            out.append({
                                "model": model, "component": c.key, "gate": c.gate.key, "position": position,
                                "group": ex["group_id"], "example": ex["example_id"], "condition": ex["condition"],
                                "anchor": point["anchor_id"], "pool": pool, "char_boundary": boundary,
                                "token_index": coordinate["token_index"], "token_id": coordinate["token_id"],
                                "prefix": ex["prompt"][:boundary], "active": active, "continuous": continuous,
                                "coefficient": e, "normalized": abs(e) * tables[c.key],
                            })
    return digest, manifest, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    digest, manifest, rows = run(args.raw, args.archive)
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for measure in ("active", "continuous", "coefficient", "normalized"):
            key = (r["model"], r["component"], r["condition"], r["position"], measure)
            grouped[key][r["group"]].append(float(r[measure]))
    table = [
        {"model": m, "component": c, "condition": role, "position": p, "measure": f,
         **summary(g, 82117, 2000)}
        for (m, c, role, p, f), g in sorted(grouped.items())
    ]
    args.output.mkdir()
    write_json(args.output / "observations.json", rows)
    write_json(args.output / "summary.json", table)
    seal(
        args.output, {"sourceManifestSha256": digest, "checkpointSha256": manifest["checkpointSha256"],
                      "split": manifest["split"], "dataset": manifest["dataset"]},
        ("observations.json", "summary.json"),
    )
    print(json.dumps({"observations": len(rows), "summaries": len(table)}))


if __name__ == "__main__":
    main()
