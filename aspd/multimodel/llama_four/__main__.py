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
            action.add_argument("--output", required=True)
            action.add_argument("--max-updates", type=int)
            action.add_argument("--stage-a-only", action="store_true")
            action.add_argument("--snapshot", action="store_true")
            action.add_argument(
                "--execute", action="store_true", help="Explicitly enter the four-owner runtime"
            )
        if name == "evaluate":
            action.add_argument(
                "--checkpoint", help="Explicit verified Stage B recovery or model-only directory"
            )
        if name == "prepare":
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
            action.add_argument("--target", choices=("medical", "finance", "sports"), required=True)
    example = sub.add_parser("example")
    example.add_argument("--output", required=True)
    summary = sub.add_parser("summary")
    summary.add_argument("--metrics", required=True)
    return command


def main():
    args = parser().parse_args()
    if args.command == "example":
        write_example(args.output)
        return
    if args.command == "summary":
        with open(args.metrics) as stream:
            rows = [json.loads(line) for line in stream]
        for event in ("update", "validation", "verified_checkpoint"):
            match = next((row for row in reversed(rows) if row["event"] == event), None)
            if match:
                print(json.dumps(match, sort_keys=True))
        return
    config = Settings.read(args.config)
    if args.command == "estimate":
        print(json.dumps(resource_estimate(config), indent=2))
        return
    if args.command in ("train", "calibrate", "evaluate"):
        if not args.execute:
            raise SystemExit("Use --execute from an explicitly prepared torchrun allocation")
        if args.max_updates is not None and args.max_updates < 0:
            raise SystemExit("--max-updates cannot be negative")
        from .run import run

        run(config, args)
        return
    sources, layouts = source_layouts(config)
    if args.command == "prepare":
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
        result = native_verify(sources, paths, args.device)
    else:
        import torch

        from .native import load_native, verify_adapter, verify_snapshot

        device = torch.device(args.device)
        for key in ("base", args.target):
            verify_snapshot(sources[key], paths[key])
        verify_adapter(paths[args.target])
        base, _ = load_native(config, layouts["base"], paths, device)
        target, _ = load_native(config, layouts[args.target], paths, device)
        result = window_probe(
            base, target, tokenizers(paths)["base"], read_localization(args.input), device
        )
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
