"""Bind the staged comparison to frozen evidence and its bounded pilot contract."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_e_gemma4 import FAMILY, ExperimentE
from aspd.multimodel.v3.experiment_e_training import COMPARISON_ARMS, ExperimentEBridge
from aspd.multimodel.v3.staged_aspd import STAGED_ARM
from aspd.multimodel.v3.uab_aspd import UAB_ARM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "assets", "input", "output", "run-dir"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--centered", type=Path)
    parser.add_argument("--arm", choices=sorted(COMPARISON_ARMS), required=True)
    parser.add_argument("--previous-staged", type=Path)
    convergence = parser.add_mutually_exclusive_group()
    convergence.add_argument("--uab-50m", action="store_true")
    convergence.add_argument("--uab-100m", action="store_true")
    parser.add_argument("--uab-resume", action="store_true")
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
        ("staged_design", config.with_name(
            "experiment_e_gemma4_uab.json" if args.arm == UAB_ARM else "experiment_e_gemma4_staged.json"
        )),
        ("staged_population", assets / "pilot-heldout-population-v2/population.json"),
    )
    if args.arm == UAB_ARM:
        if args.previous_staged is None or args.centered is not None:
            parser.error("UAB requires the previous staged comparison and its own normalization")
        evidence_paths += (("previous_staged", args.previous_staged),
                           ("uab_calibration_population", assets / "calibration-population/population.json"))
    else:
        if args.centered is None:
            parser.error("Both legacy arms require verified centered-packer evidence")
        evidence_paths += (("centered_packer_canary", args.centered),)
    if args.arm in {STAGED_ARM, UAB_ARM}:
        if args.control_sparse_match is None or args.control_exposure_match is None:
            parser.error("The staged arm requires both measured centered control comparisons")
        evidence_paths += (("control_sparse_match", args.control_sparse_match),
                           ("control_exposure_match", args.control_exposure_match))
    uab_convergence = args.uab_50m or args.uab_100m
    if args.uab_100m and not args.uab_resume:
        parser.error("The 100M milestone must resume from the verified 50M checkpoint")
    if uab_convergence:
        if args.arm != UAB_ARM:
            parser.error("The convergence diagnostic requires DA3_UAB")
        prior_run = args.run_dir.with_name("job_56001503_pilot")
        evidence["pilot_dataset"] = evidence["dataset"]
        evidence["pilot_alignment"] = evidence["alignment"]
        corpus = assets / "corpus-500m-55832415"
        evidence_paths += (
            ("dataset", corpus / "dataset.json"),
            ("alignment", corpus / "alignment.json"),
            ("uab_convergence", config.with_name("experiment_e_gemma4_uab_50m.json")),
            ("uab_pilot_benchmark", prior_run / "benchmark_report.json"),
            ("uab_pilot_heldout", assets / "uab-admission-56001503/heldout.json"),
        )
    resume_checkpoint = None
    if args.uab_resume:
        if not uab_convergence or args.arm != UAB_ARM:
            parser.error("UAB resume requires a bounded convergence diagnostic")
        milestone = "100m" if args.uab_100m else "50m"
        resume_config = config.with_name(f"experiment_e_gemma4_uab_{milestone}_resume.json")
        resume_plan = json.loads(resume_config.read_bytes())
        old_run = args.run_dir.with_name(f"job_{resume_plan['source_job']}_pilot")
        old_step = f"step-{resume_plan['source_step']:09d}"
        report = "benchmark_report.json" if args.uab_100m else f"continuation_review_{old_step.replace('-', '_')}.json"
        resume_checkpoint = old_run / "checkpoints" / old_step
        evidence_paths += (
            ("uab_resume", resume_config),
            ("uab_resume_report", old_run / report),
            ("uab_resume_auxk", old_run / "staged-auxk-canary.json"),
            ("uab_resume_transition", old_run / "uab-transition.json"),
            ("uab_resume_replay", old_run / "uab-pilot-replay.json"),
        )
        if args.uab_100m:
            evidence_paths += (("uab_resume_heldout", assets / f"uab-admission-{resume_plan['source_job']}/heldout.json"),)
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
    contract_extension = {}
    if uab_convergence:
        followup = json.loads(Path(evidence["uab_convergence"]["path"]).read_bytes())
        args.max_steps = followup["target_steps"]
        contract_extension = {"uab_convergence_sha256": evidence["uab_convergence"]["sha256"]}
    if args.uab_resume:
        if args.uab_100m:
            args.max_steps = resume_plan["target_step"]
        contract_extension["uab_resume_sha256"] = evidence["uab_resume"]["sha256"]
    write_json_immutable(args.experiment_e_contract, {
        "experiment": FAMILY, "stage": "pilot", "git_sha": args.git_sha,
        "config_sha256": sha256(config), "config_fingerprint": spec.config.fingerprint(),
        "evidence_sha256": sha256(args.experiment_e_evidence), "optimizer_steps": args.max_steps,
        "diagnostic_arm": args.arm,
        **contract_extension,
    })
    args.experiment_e_assets = assets
    args.strategy, args.mode = "model_owned", "pilot"
    args.skip_checkpoint, args.resume_checkpoint = False, resume_checkpoint
    bridge = ExperimentEBridge(config, args, args.git_sha)
    plan = bridge.verify_initial_storage()
    write_json_immutable(args.output / "initial-storage.json", plan)
    print(json.dumps(plan, sort_keys=True))
    if not plan["ready"] and not args.check_only:
        raise PermissionError("Staged ASPD storage admission failed")


if __name__ == "__main__":
    main()
