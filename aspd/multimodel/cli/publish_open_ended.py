"""Install a verified local Open-ended Discovery release for the Workbench."""

import argparse
import json
import os
from pathlib import Path

from aspd.multimodel.discovery.open_ended_cache import open_manifest, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    args = parser.parse_args()
    manifest, revision = open_manifest(args.release)
    if manifest["stage"] != "automatic-behavior-discovery-candidates":
        raise ValueError("unrecognized Workbench result")
    index = json.loads((args.release / "index.json").read_text())
    if {run["method"] for run in index["runs"]} != {f"E{i}" for i in range(7)}:
        raise ValueError("all seven clustering methods must be present")
    if len(index["contextHashes"]) != index["sampleCount"]:
        raise ValueError("incomplete context release")
    prefix = "canary-" if index["pilot"] else "development-"
    version = prefix + revision[:12]
    root = args.public / "open-ended-discovery"
    target = root / version
    target.mkdir(parents=True, exist_ok=False)
    for name in manifest["artifacts"]:
        # Fit bases stay in the provenance package. Serve measured browser assets only.
        if name.endswith((".json", ".json.gz")):
            out = target / name
            out.parent.mkdir(parents=True, exist_ok=True)
            os.link(args.release / name, out)
    pointer = root / f".active-{version}.json"
    write_json(pointer, {"version": version, "index": "index.json", "indexSha256": sha(target / "index.json")})
    pointer.replace(root / "active.json")
    print(f"Installed {target}")


if __name__ == "__main__":
    main()
