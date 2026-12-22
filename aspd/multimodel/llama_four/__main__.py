"""Command line for the portable Llama four-model ASPD release."""

import argparse
import json

from .data import build_store, write_example
from .native import snapshot_paths, source_layouts, tokenizers
from .resources import resource_estimate
from .settings import Settings, atomic_json


def assets(parser):
    parser.add_argument(
        "--model-root", help="Parent directory of base/, medical/, finance/, sports/ snapshots"
    )
    parser.add_argument("--hf-cache", help="Alternate Hugging Face cache")


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    sub = command.add_subparsers(dest="command", required=True)
    for name in (
        "estimate",
        "prepare",
        "verify-models",
        "localize",
        "train",
        "calibrate",
        "evaluate",
    ):
        action = sub.add_parser(name)
        action.add_argument("--config", required=True)
        if name != "estimate":
            assets(action)
        if name in ("train", "calibrate", "evaluate"):
            action.add_argument("--corpus", required=True)
            action.add_argument("--review-contract")
            action.add_argument("--output", required=True)
            action.add_argument("--max-updates", type=int)
            if name == "train":
                action.add_argument("--stop-at-sparse-update", type=int)
                action.add_argument("--deadline-epoch", type=float)
                action.add_argument("--profile-phases", action="store_true")
                action.add_argument("--checkpoint-reserve-seconds", type=int, default=1800)
            action.add_argument("--stage-a-only", action="store_true")
            action.add_argument("--snapshot", action="store_true")
            action.add_argument(
                "--execute", action="store_true", help="Explicitly enter the four-owner runtime"
            )
        if name in ("estimate", "train", "prepare"):
            action.add_argument(
                "--storage-root",
                action="append",
                default=[],
                help="All project-owned artifact, checkpoint, cache and staging roots. Repeat for each root.",
            )
            action.add_argument(
                "--lustre-project-id", type=int, help="Project quota ID for the output directory"
            )
        if name == "estimate":
            action.add_argument("--run-dir", help="Check a proposed new run path against storage")
            action.add_argument("--snapshot", action="store_true")
            action.add_argument(
                "--combined-preflight",
                action="store_true",
                help="Budget both fresh preflight trajectories",
            )
        if name == "evaluate":
            action.add_argument("--replay-anchors-per-pool", type=int, default=0)
            action.add_argument(
                "--checkpoint", help="Explicit verified Stage B recovery or model-only directory"
            )
        if name == "prepare":
            action.add_argument("--max-database-bytes", type=int)
            action.add_argument("--input", required=True)
            action.add_argument("--exclusions")
            action.add_argument("--output", required=True)
        if name in ("verify-models", "localize"):
            action.add_argument("--device", required=True)
            action.add_argument("--output", required=True)
            action.add_argument("--execute", action="store_true")
        if name == "verify-models":
            action.add_argument("--download", action="store_true")
        if name == "localize":
            action.add_argument("--input", required=True)
            action.add_argument(
                "--control-input", help="Optional held-out general contrastive prompts"
            )
            action.add_argument("--target", choices=("medical", "finance", "sports"), required=True)
    receipt = sub.add_parser("verify-preflight")
    receipt.add_argument("--config", required=True)
    receipt.add_argument("--native", required=True)
    receipt.add_argument("--trajectory", action="append", default=[])
    receipt.add_argument("--output", required=True)
    receipt.add_argument("--full-capacity-run")
    example = sub.add_parser("example")
    example.add_argument("--output", required=True)
    summary = sub.add_parser("summary")
    summary_path = summary.add_mutually_exclusive_group(required=True)
    summary_path.add_argument(
        "--run-dir", help="Run directory containing metrics for all four owners"
    )
    summary_path.add_argument(
        "--metrics", help="Legacy argument. Reads every owner log alongside this file"
    )
    summary.add_argument("--output", help="Optional JSON destination")
    summary.add_argument(
        "--training-window-updates",
        type=int,
        default=64,
        help="Stage B update span for reporting sampled training firing counts",
    )
    return command


def main():
    args = parser().parse_args()
    if args.command == "example":
        write_example(args.output)
        return
    if args.command == "summary":
        from pathlib import Path

        from .metrics import aggregate

        report = aggregate(
            args.run_dir or Path(args.metrics).parent,
            training_window_updates=args.training_window_updates,
        )
        if args.output:
            atomic_json(args.output, report)
        else:
            print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
        return
    config = Settings.read(args.config)
    if args.command == "verify-preflight":
        from pathlib import Path

        from .preflight import compare_runs, full_capacity_receipt, verify_native_receipt
        from .settings import digest

        native = verify_native_receipt(json.loads(Path(args.native).read_text()), config)
        trajectories = args.trajectory
        if trajectories and (
            len(trajectories) != 2 or len({Path(p).resolve() for p in trajectories}) != 2
        ):
            raise ValueError("Supply exactly two distinct trajectories")
        if args.full_capacity_run:
            if trajectories:
                raise ValueError("Reduced and full-capacity verification require separate receipts")
            result = full_capacity_receipt(config, args.full_capacity_run)
        else:
            result = (
                compare_runs(config, trajectories) if trajectories else {"status": "NATIVE_PASS"}
            )
        atomic_json(
            args.output,
            {
                **result,
                "native": native,
                "native_sha256": digest(args.native),
                "config_sha256": digest(args.config),
                "source_manifest_sha256": digest(config.source_manifest),
                "selected_layers": config.layers,
            },
        )
        return
    if args.command == "estimate":
        sizing = resource_estimate(config)
        from .storage import ProjectStorage, combined_preflight_plan, startup_growth

        if args.combined_preflight:
            sizing["combined_preflight"] = combined_preflight_plan(
                sizing["bytes"],
                reserve=config.reserve_bytes,
                snapshot=args.snapshot,
            )
        if args.run_dir or args.storage_root or args.lustre_project_id is not None:
            if not args.run_dir or not args.storage_root:
                raise SystemExit(
                    "Storage estimation requires --run-dir and all --storage-root arguments"
                )
            storage = ProjectStorage(
                args.storage_root,
                args.run_dir,
                ceiling=config.project_ceiling_bytes,
                reserve=config.reserve_bytes,
                lustre_project_id=args.lustre_project_id,
                synthetic=config.synthetic,
            )
            growth = startup_growth(
                sizing["bytes"], None, None, dense_only=False, snapshot=args.snapshot
            )
            if args.combined_preflight:
                from pathlib import Path

                if Path(args.run_dir).exists():
                    raise SystemExit("Combined preflight requires a new output directory")
                growth = sizing["combined_preflight"]["combined_additional_peak_bytes"]
            sizing["fresh_run_storage_admission"] = storage.check(growth)
        print(json.dumps(sizing, indent=2))
        return
    if args.command in ("train", "calibrate", "evaluate"):
        if not args.execute:
            raise SystemExit("Use --execute from an explicitly prepared torchrun allocation")
        if args.command == "evaluate" and not 0 <= args.replay_anchors_per_pool <= 32:
            raise SystemExit("--replay-anchors-per-pool must be between 0 and 32")
        if args.max_updates is not None and args.max_updates < 0:
            raise SystemExit("--max-updates cannot be negative")
        if args.command == "train":
            ceiling = args.stop_at_sparse_update
            if ceiling is not None and (
                args.stage_a_only
                or args.max_updates is not None
                or not 1 <= ceiling <= config.sparse_updates
            ):
                raise SystemExit(
                    "--stop-at-sparse-update requires a valid stage-local ceiling and no conflicting stop option"
                )
            if args.checkpoint_reserve_seconds < 1:
                raise SystemExit("Checkpoint reserve must be positive")
        if args.command == "train" and not config.synthetic and not args.storage_root:
            raise SystemExit(
                "Real training requires --storage-root for each project-owned storage root"
            )
        from .run import run

        run(config, args)
        return
    sources, layouts = source_layouts(config)
    if args.command == "prepare":
        from .review import PRODUCTION

        if config.protocol == PRODUCTION or args.max_database_bytes is not None:
            from .storage import ProjectStorage

            budget = args.max_database_bytes
            if budget is None or budget < 2**20 or not args.storage_root:
                raise ValueError("Declare a bounded database size and all project storage roots")
            storage = ProjectStorage(
                args.storage_root,
                args.output,
                ceiling=config.project_ceiling_bytes,
                reserve=config.reserve_bytes,
                lustre_project_id=args.lustre_project_id,
                synthetic=config.synthetic,
            )
            # Staging and SQLite transaction overhead can coexist with the database.
            storage.check(2 * budget)
        paths = (
            snapshot_paths(sources, args.model_root, args.hf_cache)
            if not config.synthetic
            else None
        )
        if paths:
            from .native import verify_snapshot

            for key, path in paths.items():
                verify_snapshot(sources[key], path, verify_weights=False)
        print(
            build_store(
                args.input,
                args.output,
                tokenizers(paths) if paths else None,
                config,
                args.exclusions,
                max_database_bytes=args.max_database_bytes,
            )
        )
        return
    if not args.execute:
        raise SystemExit("Explicit --execute required for native model forward")
    if config.synthetic:
        raise SystemExit("Use CPU tests to validate synthetic models")
    paths = snapshot_paths(
        sources, args.model_root, args.hf_cache, download=getattr(args, "download", False)
    )
    from .verification import native_verify, read_localization, window_probe

    if args.command == "verify-models":
        result = native_verify(config, sources, layouts, paths, args.device)
    else:
        import torch

        from .native import load_native, verify_adapter, verify_snapshot

        device = torch.device(args.device)
        for key in ("base", args.target):
            verify_snapshot(sources[key], paths[key])
        verify_adapter(paths[args.target])
        base, _ = load_native(config, layouts["base"], paths, device, keep_reference=False)
        target, _ = load_native(config, layouts[args.target], paths, device, keep_reference=False)
        result = window_probe(
            base,
            target,
            tokenizers(paths)["base"],
            read_localization(args.input),
            device,
            controls=read_localization(args.control_input) if args.control_input else None,
        )
    atomic_json(args.output, result)
    if args.command == "verify-models":
        from .preflight import verify_native_receipt

        verify_native_receipt(result, config)


if __name__ == "__main__":
    main()
