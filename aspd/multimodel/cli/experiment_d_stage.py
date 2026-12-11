"""Bind an approved Experiment D pilot scope to immutable stage evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_d import (
    FAMILY,
    PILOT_STAGES,
    STATIC_EVIDENCE,
    STORAGE_CEILING,
    ExperimentD,
    require,
)


def ref(path):
    return EvidenceRef(path=path.resolve(), sha256=sha256(path)).model_dump(mode="json")


def bind_stage(config, scope_path, scope_sha, static, git_sha, steps, extra):
    spec = ExperimentD(config)
    scope = json.loads(scope_path.read_bytes())
    require(
        sha256(scope_path) == scope_sha and scope.get("experiment") == FAMILY
        and scope.get("git_sha") == git_sha
        and scope.get("config_sha256") == sha256(config)
        and scope.get("static_sha256") == sha256(static)
        and scope.get("project_storage_ceiling_bytes") == STORAGE_CEILING
        and scope.get("steps") == list(PILOT_STAGES)
        and scope.get("researcher_reply") == "Tôi duyệt. Bạn kiểm tra code kỹ rồi thì oke"
        and scope.get("researcher_continuation")
        == "Sao lại chưa hoàn tất bạn đùa tôi à hoàn thiện rồi submit đi",
        "Experiment D approval does not bind this exact pilot workflow",
    )
    evidence = json.loads(static.read_bytes())
    require(STATIC_EVIDENCE <= set(evidence) <= STATIC_EVIDENCE | {"probability_replication"},
            "Pilot static evidence changed")
    if steps != 4:
        require(set(extra) == ({"predecessor", "auxk_canary"} if steps == 500 else
                               {"predecessor", "auxk_canary", "original_preflight", "early_auxk_canary"}),
                "Required predecessor stage evidence is missing")
    elif extra:
        raise PermissionError("Pilot preflight cannot bind predecessor evidence")
    evidence.update({key: ref(value) for key, value in extra.items()})
    for value in evidence.values():
        EvidenceRef.model_validate(value).load()
    return evidence, {
        "experiment": FAMILY, "git_sha": git_sha, "config_fingerprint": spec.fingerprint(),
        "steps": steps, "stage": PILOT_STAGES[steps], "project_storage_ceiling_bytes": STORAGE_CEILING,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "static", "scope", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scope-sha256", required=True)
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--steps", type=int, choices=PILOT_STAGES, required=True)
    keys = ("predecessor", "auxk_canary", "original_preflight", "early_auxk_canary")
    for field in keys:
        parser.add_argument("--" + field.replace("_", "-"), type=Path)
    args = parser.parse_args()
    extra = {field: getattr(args, field) for field in keys if getattr(args, field) is not None}
    evidence, auth = bind_stage(
        args.config, args.scope, args.scope_sha256, args.static, args.git_sha, args.steps, extra,
    )
    args.output.mkdir(parents=True)
    path = args.output / "evidence.json"
    write_json_immutable(path, evidence)
    write_json_immutable(args.output / "authorization.json", auth | {"evidence_sha256": sha256(path)})


if __name__ == "__main__":
    main()
