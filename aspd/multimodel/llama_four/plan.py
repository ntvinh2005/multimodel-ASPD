"""Print an Experiment F launch and dependency plan; this module never invokes Slurm."""

import argparse
import json
import shlex
from pathlib import Path

from .settings import EXPLORATORY, MAIN_PROTOCOLS, Settings


def dry_plan(args):
    config = Settings.read(args.config)
    config.require(*MAIN_PROTOCOLS)
    root = Path(args.run_root)
    script = "scripts/llama_four_aspd/experiment_f/hipergator.sbatch"
    modules = ["python", "-m"]
    pipeline = []
    storage = [word for path in args.storage_root for word in ("--storage-root", path)]
    if args.lustre_project_id is not None:
        storage += ["--lustre-project-id", str(args.lustre_project_id)]
    shared = ["--config", args.config, "--model-root", args.models]
    run, corpus = str(root / "main"), str(root / "corpus.sqlite")
    native = [*shared, "--corpus", corpus, "--output", run]
    reviewed = [*native, "--review-contract", str(root / "review.json")]
    variant_directory = "experiment_f" if config.unified else "legacy_partitioned"
    behavior_shared = (
        shared
        if config.protocol != EXPLORATORY
        else [
            "--config",
            f"configs/llama_four_aspd/{variant_directory}/main100m.json",
            "--model-root",
            args.models,
        ]
    )

    def job(name, phase, gpus, hours, ram, cmd, inputs, outputs, prerequisites):
        qos = args.qos if gpus else getattr(args, "cpu_qos", None) or args.qos
        base = [
            "sbatch",
            f"--account={args.account}",
            f"--qos={qos}",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=16",
            f"--mem={ram}G",
            f"--time={hours}:00:00",
        ]
        if gpus:
            partition = getattr(args, "gpu_partition", "hpg-b200")
            gres = getattr(args, "gpu_gres", "gpu:b200")
            base += [f"--partition={partition}", f"--gres={gres}:{gpus}"]
        else:
            base += [f"--partition={args.cpu_partition}"]
        if not config.unified and phase in ("reduced", "full-capacity"):
            variable, name = (
                ("ASPD_REDUCED_CONFIG", "reduced_gpu_smoke")
                if phase == "reduced"
                else ("ASPD_FULL_CONFIG", "full_capacity_qualification")
            )
            base += [
                f"--export=ALL,{variable}=configs/llama_four_aspd/legacy_partitioned/{name}.json"
            ]
        pipeline.append(
            {
                "name": name,
                "execution": shlex.join([*base, script, phase, "--execute", *cmd]),
                "dependencies_and_manual_gates": prerequisites,
                "inputs": inputs,
                "outputs": outputs,
                "gpus": gpus,
                "requested_wall_hours": hours,
            }
        )

    job(
        "corpus",
        "corpus",
        0,
        args.corpus_hours,
        64,
        [
            *shared,
            "--input",
            str(root / "approved-documents.jsonl"),
            "--exclusions",
            str(root / "exclusions.json"),
            "--output",
            corpus,
            "--max-database-bytes",
            str(args.database_budget_bytes),
            *storage,
        ],
        ["licensed, ordered documents", "sealed exclusions", "CPU storage check"],
        [corpus, "corpus.json"],
        ["review source licenses and projected storage"],
    )
    job(
        "behavior",
        "behavior",
        1,
        2,
        80,
        [
            *behavior_shared,
            "--upstream",
            str(root / "turner"),
            "--independent",
            str(root / "behavior-prompts.json"),
            "--design",
            str(root / "behavior-design.json"),
            "--registry",
            str(root / "evaluation-role-registry.json"),
            "--launch-approval",
            str(root / "behavior-launch-approval.json"),
            "--device",
            "cuda:0",
            "--samples",
            "4",
            "--turner-samples",
            "8",
            "--output",
            str(root / "behavior"),
        ],
        ["four pinned snapshots", "frozen independent prompts"],
        ["private archive and blinded packet"],
        ["authorize follow-up native evaluation"],
    )
    for split in ("discovery", "confirmation"):
        for target in ("medical", "finance", "sports"):
            selection = (
                ["--selection", str(root / "selection.json")] if split == "confirmation" else []
            )
            job(
                f"window_{split}_{target}",
                "window",
                1,
                args.localization_hours,
                96,
                [
                    *behavior_shared,
                    "--behavior",
                    str(root / f"{split}-behavior.jsonl"),
                    "--protocol",
                    str(root / "localization-protocol.json"),
                    "--rule",
                    str(root / "localization-rule.json"),
                    "--controls",
                    str(root / f"{split}-controls.jsonl"),
                    "--device",
                    "cuda:0",
                    "--target",
                    target,
                    "--output",
                    str(root / f"window-{split}-{target}.json"),
                    *selection,
                ],
                [f"sealed {split} prompts and controls", "verified snapshots"],
                ["native swap receipt"],
                [
                    "behavioral qualification"
                    if split == "discovery"
                    else "frozen common-window nomination"
                ],
            )
    job(
        "reduced_gpu",
        "reduced",
        4,
        4,
        256,
        [args.models, str(root / "reduced.sqlite"), str(root / "reduced"), *storage],
        ["reduced aligned corpus", "verified snapshots", "combined storage admission"],
        ["native and reduced replay receipts"],
        ["separate GPU preflight approval and reviewed window"],
    )
    job(
        "full_gpu",
        "full-capacity",
        4,
        8,
        256,
        [args.models, str(root / "full-qual.sqlite"), str(root / "full-qual"), *storage],
        ["full-shape aligned subset", "verified snapshots", "single-run storage admission"],
        ["full-capacity memory, timing and reload receipt"],
        ["reduced NCCL pass", "reviewed window"],
    )
    job(
        "stage_a",
        "stage-a",
        4,
        args.training_hours,
        256,
        [*reviewed, *storage],
        ["approved review contract", corpus],
        ["dense recovery and held-out metrics"],
        ["all qualification gates and explicit training authorization"],
    )
    if not config.unified:
        job(
            "calibrate",
            "calibrate",
            4,
            4,
            256,
            [*reviewed, *storage],
            ["completed dense checkpoint", "calibration split"],
            ["bound Delta calibration"],
            ["dense validation and immutable checkpoint review"],
        )
    for step in config.milestones:
        job(
            f"sparse_{step}",
            "sparse",
            4,
            args.training_hours,
            256,
            [
                *reviewed,
                *storage,
                "--stop-at-sparse-update",
                str(step),
                *(["--snapshot"] if step in config.retained_snapshots else []),
            ],
            ["verified predecessor", corpus]
            + ([] if config.unified else ["bound Delta calibration"]),
            ["verified recovery", "fixed held-out metrics"],
            ["previous interval reached intended step"],
        )
    for phase, gpus, cmd, outputs in (
        (
            "heldout",
            4,
            [*native, "--checkpoint", args.checkpoint],
            ["explicit checkpoint evaluation"],
        ),
        (
            "export",
            0,
            [
                "--config",
                args.config,
                "--run-dir",
                run,
                "--checkpoint",
                args.checkpoint,
                "--output",
                str(root / "workbench.json"),
            ],
            ["verified metadata and measured evaluation index"],
        ),
    ):
        job(
            phase,
            phase,
            gpus,
            4,
            256 if gpus else 32,
            cmd,
            ["verified checkpoint"],
            outputs,
            ["terminal sparse milestone"],
        )
    return {
        "commands_only": True,
        "execution_protocol": config.protocol,
        "objective_variant": config.variant,
        "manual_review_required": True,
        "cpu_followups": {
            "capacity": shlex.join(
                [
                    *modules,
                    "aspd.multimodel.llama_four.corpus_audit",
                    "qualify",
                    "--config",
                    args.config,
                    "--corpus",
                    corpus,
                    "--output",
                    str(root / "capacity.json"),
                ]
            ),
            "behavior": "python -m aspd.multimodel.llama_four.behavior score --help",
            "window_selection": "python -m aspd.multimodel.llama_four.localization select --help",
        },
        "plan": pipeline,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/llama_four_aspd/experiment_f/main100m.json")
    for field in ("account", "qos", "cpu-partition", "models", "run-root", "checkpoint"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--cpu-qos", help="Site CPU QoS, defaulting to --qos")
    parser.add_argument("--gpu-partition", default="hpg-b200")
    parser.add_argument("--gpu-gres", default="gpu:b200", help="Site GRES name before the count")
    parser.add_argument("--storage-root", action="append", required=True)
    parser.add_argument("--lustre-project-id", type=int)
    parser.add_argument(
        "--training-hours",
        type=int,
        required=True,
        help="Set each bounded stage request using observed runtime and site policy",
    )
    parser.add_argument("--database-budget-bytes", type=int, required=True)
    parser.add_argument("--corpus-hours", type=int, default=4)
    parser.add_argument("--localization-hours", type=int, default=4)
    args = parser.parse_args()
    if args.database_budget_bytes < 2**20:
        parser.error("Provide a reviewed database budget of at least 1 MiB")
    if min(args.training_hours, args.corpus_hours, args.localization_hours) < 1:
        parser.error("Positive requested walltime is required")
    print(json.dumps(dry_plan(args), indent=2))


if __name__ == "__main__":
    main()
