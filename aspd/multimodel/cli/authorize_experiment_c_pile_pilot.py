"""Bind a recorded Pile-control pilot approval to measured stage evidence."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import ExperimentC, sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef

SCHEMA = "olmo_pile_control_pilot_v1"
STAGES = {4: "preflight", 500: "pilot", 1221: "pilot"}
STORAGE_CEILING = 1_450_000_000_000
STATIC_KEYS = {"source_verification", "dataset", "alignment", "c0", "c1"}


def bind_approval(config_path, static_path, scope_path, git_sha, scope_sha256):
    config = ExperimentC.load(config_path)
    scope = json.loads(scope_path.read_bytes())
    static = json.loads(static_path.read_bytes())
    expected = {
        "schema_version": SCHEMA,
        "experiment": config.experiment_family,
        "git_sha": git_sha,
        "config_file_sha256": sha256(config_path),
        "scientific_configuration_sha256": config.fingerprint(),
        "static_evidence_sha256": sha256(static_path),
        "arm": "pile_control",
        "optimizer_steps": list(STAGES),
        "project_storage_ceiling_bytes": STORAGE_CEILING,
    }
    if (
        sha256(scope_path) != scope_sha256
        or not re.fullmatch(r"[0-9a-f]{40}", git_sha)
        or set(static) != STATIC_KEYS
        or any(scope.get(key) != value for key, value in expected.items())
        or not scope.get("approved_request")
        or not scope.get("researcher_reply")
    ):
        raise PermissionError("Pile pilot approval differs from the pinned execution scope")
    dataset = EvidenceRef.model_validate(static["dataset"]).load()
    if dataset.get("related_order_pilot", {}).get("arm") != "pile_control":
        raise PermissionError("Pile pilot requires the certified Pile-only related stream")
    return config, static


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "static", "scope"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--scope-sha256", required=True)
    parser.add_argument("--steps", type=int, choices=STAGES)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config, static = bind_approval(
        args.config, args.static, args.scope, args.git_sha, args.scope_sha256
    )
    if args.steps is None and args.evidence is None and args.output is None:
        return
    if args.steps is None or args.evidence is None or args.output is None:
        parser.error("steps, evidence and output are required together")
    evidence = json.loads(args.evidence.read_bytes())
    if any(evidence.get(key) != value for key, value in static.items()):
        raise PermissionError("stage evidence changed a pinned Pile pilot input")
    stage = STAGES[args.steps]
    authorization = {
        "experiment": config.experiment_family,
        "git_sha": args.git_sha,
        "scientific_configuration_sha256": config.fingerprint(),
        "selected_layers": list(config.selected_layers),
        "runtime": {"gpu_class": "b200", "gpu_count": 2, "world_size": 2},
        "project_storage_ceiling_bytes": STORAGE_CEILING,
        "stage": stage,
        "evidence": evidence,
        "authorized_exposures": args.steps * 8192,
    }
    config.training_admission(
        stage,
        authorization,
        git_sha=args.git_sha,
        config_sha=config.fingerprint(),
        evidence=evidence,
        steps=args.steps,
    )
    write_json_immutable(args.output, authorization)


if __name__ == "__main__":
    main()
