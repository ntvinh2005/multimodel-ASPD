"""Derive review examples from measured, eligible model-view votes without refitting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from aspd.multimodel.discovery.open_ended_cache import open_manifest, seal, sha, write_json


def cross_view_examples(run, pattern, limit=4):
    ordinal = pattern["ordinal"]
    eligible = pattern["views"]
    if len(eligible) < 2:
        return []
    rows = []
    for sample in run["samples"]:
        if sample["split"] != "development":
            continue
        memberships = sample["viewMemberships"]
        if any(view not in memberships for view in eligible):
            continue
        yes = sum(ordinal in memberships[view] for view in eligible)
        disagreement = yes * (len(eligible) - yes)
        if disagreement:
            rows.append((disagreement, sample["scores"][ordinal], sample["id"]))
    return [row[2] for row in sorted(rows, key=lambda row: (-row[0], -row[1], row[2]))[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fitted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, revision = open_manifest(args.fitted, ["index.json"])
    index = json.loads((args.fitted / "index.json").read_text())
    if root["stage"] != "automatic-behavior-discovery-candidates" or index["pilot"]:
        raise ValueError("a sealed discovery/development fit is required")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    replacements = {"index.json"}
    for ref in index["runs"]:
        if ref["method"] not in ("E4", "E6"):
            continue
        name = ref["path"]
        open_manifest(args.fitted, [name])
        run = json.loads((args.fitted / name).read_text())
        for pattern in run["patterns"]:
            pattern["examples"]["disagreement"] = cross_view_examples(run, pattern)
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, run)
        ref["sha256"] = sha(path)
        replacements.add(name)
    index["fittedReleaseSha256"] = revision
    index["disagreementDefinition"] = "At least one eligible fitted model view supports the pattern and at least one other eligible view does not."
    write_json(args.output / "index.json", index)
    for name in root["artifacts"]:
        if name not in replacements:
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(args.fitted / name, path)
    seal(args.output, {
        "stage": root["stage"], "config_sha256": root["config_sha256"], "profiles": root["profiles"],
        "fitted_release_sha256": revision, "review_source_sha256": sha(Path(__file__)), "pilot": False,
    }, root["artifacts"])
    print(f"Sealed review examples at {args.output}")


if __name__ == "__main__":
    main()
