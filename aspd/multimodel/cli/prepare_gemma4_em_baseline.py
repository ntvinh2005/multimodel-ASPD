"""Bind the approved bounded Gemma 4 DA0 run to the frozen pilot evidence."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_e_gemma4 import FAMILY, OUTPUT
from aspd.multimodel.v3.experiment_e_training import (
    BASELINE_STEPS,
    CENTERED_PACKER_ARM,
    PREFLIGHT_STEPS,
    ExperimentEBridge,
)

CONFIG = Path("configs/multimodel/aspd_v3/experiment_e_gemma4_em.yaml")


def reference(path):
    return {"path": str(path.resolve(strict=True)), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "input", "output", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--stage", choices=("preflight", "pilot"), required=True)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--auxk-canary", type=Path)
    parser.add_argument("--centered-packer-canary", type=Path)
    parser.add_argument("--storage-only", action="store_true")
    args = parser.parse_args()
    records = json.loads(args.input.read_bytes())
    records = {name: records[name] for name in ("native", "window", "calibration", "dataset", "alignment")}
    arm = "DA0"
    if args.centered_packer_canary:
        arm = CENTERED_PACKER_ARM
        records["centered_packer_canary"] = reference(args.centered_packer_canary)
    steps, resume = PREFLIGHT_STEPS, None
    if args.stage == "pilot":
        if not args.preflight_report or not args.auxk_canary:
            parser.error("The bounded baseline requires the precise preflight and active AuxK canary")
        report = json.loads(args.preflight_report.read_bytes())
        resume = Path(report["checkpoint_path"])
        if not resume.is_relative_to(OUTPUT):
            parser.error("Unexpected baseline checkpoint directory")
        records.update(predecessor=reference(args.preflight_report), auxk_canary=reference(args.auxk_canary))
        steps = BASELINE_STEPS

    args.output.mkdir()
    evidence_path = args.output / "evidence.json"
    contract_path = args.output / "contract.json"
    write_json_immutable(evidence_path, records)
    prior = json.loads((args.input.parent / "contract.json").read_bytes())
    write_json_immutable(contract_path, {
        "experiment": FAMILY, "diagnostic_arm": arm, "stage": args.stage,
        "git_sha": args.git_sha, "config_sha256": sha256(CONFIG),
        "config_fingerprint": prior["config_fingerprint"],
        "optimizer_steps": steps, "evidence_sha256": sha256(evidence_path),
    })
    bridge = ExperimentEBridge(CONFIG, SimpleNamespace(
        mode=args.stage, max_steps=steps, strategy="model_owned", skip_checkpoint=False,
        experiment_e_assets=args.assets, experiment_e_evidence=evidence_path,
        experiment_e_contract=contract_path, run_dir=args.run_dir, resume_checkpoint=resume,
    ), args.git_sha)
    if args.storage_only:
        print(json.dumps(bridge.verify_initial_storage(), sort_keys=True))
    elif resume is not None:
        print(resume)


if __name__ == "__main__":
    main()
