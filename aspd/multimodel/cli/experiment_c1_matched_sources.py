"""Prepare and inspect Experiment C.1 without performing optimizer updates."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c1 import POOLS, MatchedSources, certify, validate_auxk_receipt


def evidence_ref(path):
    return {"path": str(path.resolve(strict=True)), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    alignment = sub.add_parser("align")
    alignment.add_argument("--git-sha", required=True)
    alignment.add_argument("--pools", type=int, default=POOLS)
    alignment.add_argument("--output", type=Path, required=True)
    storage = sub.add_parser("storage")
    storage.add_argument("--ceiling", type=int)
    auxk = sub.add_parser("auxk-receipt")
    auxk.add_argument("--git-sha", required=True)
    auxk.add_argument("--width-2048", required=True, type=Path)
    auxk.add_argument("--width-2304", required=True, type=Path)
    auxk.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "auxk-receipt":
        result = {
            "git_sha": args.git_sha,
            "widths": {
                "2048": evidence_ref(args.width_2048),
                "2304": evidence_ref(args.width_2304),
            },
        }
        validate_auxk_receipt(result, args.git_sha)
    else:
        spec = MatchedSources(args.config)
        if args.command == "align":
            result = certify(spec, args.git_sha, pool_count=args.pools)
        else:
            result = spec.storage_plan(ceiling=args.ceiling)
    if getattr(args, "output", None):
        with args.output.open("x") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
        result = {key: value for key, value in result.items() if key != "pool_digests"}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
