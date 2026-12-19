"""Bind the staged comparison to frozen evidence and its bounded pilot contract."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_e_gemma4 import FAMILY, ExperimentE
from aspd.multimodel.v3.experiment_e_training import ExperimentEBridge
from aspd.multimodel.v3.staged_aspd import STAGED_ARM, STAGED_ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "assets", "input", "centered", "output", "run-dir"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--arm", choices=sorted(STAGED_ARMS), required=True)
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--control-sparse-match", type=Path)
    parser.add_argument("--control-exposure-match", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    config = args.config.resolve(strict=True)
    assets = args.assets.resolve(strict=True)
    spec = ExperimentE(config, json.loads((assets / "base/config.json").read_bytes()))
    evidence = json.loads(args.input.read_bytes())
    evidence_paths = (
        ("centered_packer_canary", args.centered),
        ("staged_design", config.with_name("experiment_e_gemma4_staged.json")),
        ("staged_population", assets / "pilot-heldout-population-v2/population.json"),
    )
    if args.arm == STAGED_ARM:
        if args.control_sparse_match is None or args.control_exposure_match is None:
            parser.error("The staged arm requires both measured centered control comparisons")
        evidence_paths += (("control_sparse_match", args.control_sparse_match),
                           ("control_exposure_match", args.control_exposure_match))
    for name, path in evidence_paths:
        path = path.resolve(strict=True)
        evidence[name] = {"path": str(path), "sha256": sha256(path)}

    args.output.mkdir(exist_ok=False, parents=True)
    args.experiment_e_evidence = args.output / "evidence.json"
    args.experiment_e_contract = args.output / "contract.json"
    write_json_immutable(args.experiment_e_evidence, evidence)
    design = json.loads(Path(evidence["staged_design"]["path"]).read_bytes())
    args.max_steps = design["pilot_steps"]
    if args.arm == STAGED_ARM:
        args.max_steps = design["dense_steps"] + design["sparse_extension_steps"]
    write_json_immutable(args.experiment_e_contract, {
        "experiment": FAMILY, "stage": "pilot", "git_sha": args.git_sha,
        "config_sha256": sha256(config), "config_fingerprint": spec.config.fingerprint(),
        "evidence_sha256": sha256(args.experiment_e_evidence), "optimizer_steps": args.max_steps,
        "diagnostic_arm": args.arm,
    })
    args.experiment_e_assets = assets
    args.strategy, args.mode = "model_owned", "pilot"
    args.skip_checkpoint, args.resume_checkpoint = False, None
    bridge = ExperimentEBridge(config, args, args.git_sha)
    plan = bridge.verify_initial_storage()
    write_json_immutable(args.output / "initial-storage.json", plan)
    print(json.dumps(plan, sort_keys=True))
    if not plan["ready"] and not args.check_only:
        raise PermissionError("Staged ASPD storage admission failed")


if __name__ == "__main__":
    main()
