"""Verify completed GPU qualification and seal its compact review evidence on CPU."""

import argparse
import fcntl
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from aspd.multimodel.llama_four.gpu_evidence import validate_gpu
from aspd.multimodel.llama_four.preflight import qualification_receipt
from aspd.multimodel.llama_four.settings import (
    FULL,
    MAIN_PROTOCOLS,
    REDUCED,
    Settings,
    atomic_json,
    digest,
)
from aspd.multimodel.llama_four.storage import allocated_bytes

STAGES = ("stage-a", "stage-b", "snapshots")


def run_evidence(root):
    """Include the receipts and per-rank journals while omitting resumable tensor payloads."""
    for name in ("run.json", "calibration.json", "effective-weights.json"):
        yield Path(name), root / name
    for rank in range(4):
        path = root / f"metrics-{rank}.jsonl"
        yield path.relative_to(root), path
    attempts = sorted((root / "attempts").glob("*.json"))
    if not attempts:
        raise ValueError(f"No attempt lineage in {root}")
    for path in (*attempts, *(root / "milestones").glob("*.json")):
        yield path.relative_to(root), path
    for stage in STAGES:
        for checkpoint in sorted((root / stage).glob("step-*")):
            if not (checkpoint / "COMPLETE").is_file():
                continue
            relative = Path("checkpoint-metadata") / stage / checkpoint.name
            yield relative / "original-completion-marker.json", checkpoint / "COMPLETE"
            yield relative / "manifest.json", checkpoint / "manifest.json"
            for rank in range(4):
                owner = Path(f"rank-{rank:05d}")
                for name in ("sidecar.json", "payload_sha256.json", "dcp/.metadata"):
                    yield relative / owner / name, checkpoint / owner / name


def copy_evidence(destination, inputs):
    inventory = {}
    for relative, source in inputs:
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Expected a regular evidence file: {source}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = digest(source)
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        if digest(target) != expected:
            raise ValueError(f"Evidence changed during sealing: {source}")
        inventory[str(relative)] = {"sha256": expected, "bytes": target.stat().st_size}
    return inventory


def sync_directory(directory):
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def seal(args):
    config, main = Settings.read(args.config), Settings.read(args.main_config)
    config.require(FULL, REDUCED)
    main.require(*MAIN_PROTOCOLS)
    if digest(main.source_manifest) != digest(config.source_manifest):
        raise ValueError("Qualification and main model manifests differ")
    roots = [path.resolve(strict=True) for path in args.run]
    output = args.output.resolve()
    expected_runs = 1 if config.protocol == FULL else 2
    if len(roots) != expected_runs or len(set(roots)) != expected_runs:
        raise ValueError(f"Expected {expected_runs} distinct trajectories")
    if output.exists() or any(output.is_relative_to(root) for root in roots):
        raise ValueError("Use a new archive path outside the qualification run directories")
    with ExitStack() as stack:
        for root in sorted(roots):
            lock = stack.enter_context((root / ".writer.lock").open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        native_sha = digest(args.native)
        receipt = qualification_receipt(
            config, args.config, roots, json.loads(args.native.read_text()), native_sha
        )
        kind = "full" if config.protocol == FULL else "reduced"
        validate_gpu(
            receipt,
            main,
            kind,
            code=receipt["execution_sha256"],
            source=receipt["source_manifest_sha256"],
            models=receipt["models"],
            weights=receipt["merged_weights_sha256"],
            margin=0.15,
        )
        if digest(args.corpus_manifest) != receipt["identity"]["dataset_manifest_sha256"] or any(
            json.loads((root / "run.json").read_text())["identity"]["dataset_manifest_sha256"]
            != receipt["identity"]["dataset_manifest_sha256"]
            for root in roots
        ):
            raise ValueError("Corpus manifest must match every verified trajectory")
        inputs = [
            (Path("native.json"), args.native),
            (Path("qualification-config.json"), args.config),
            (Path("main-config.json"), args.main_config),
            (Path("source-manifest.json"), Path(config.source_manifest)),
            (Path("corpus-manifest.json"), args.corpus_manifest),
        ]
        for index, root in enumerate(roots):
            inputs.extend((Path(f"run-{index}") / rel, path) for rel, path in run_evidence(root))
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".qualification-seal-") as temp:
            staging = Path(temp) / "bundle"
            inventory = copy_evidence(staging, inputs)
            for name, expected in (
                ("native.json", native_sha),
                ("source-manifest.json", receipt["source_manifest_sha256"]),
                ("corpus-manifest.json", receipt["identity"]["dataset_manifest_sha256"]),
                ("qualification-config.json", receipt["identity"]["config_file_sha256"]),
            ):
                if inventory[name]["sha256"] != expected:
                    raise ValueError(
                        f"Evidence no longer matches the qualification receipt: {name}"
                    )
            atomic_json(staging / "qualification.json", receipt)
            inventory["qualification.json"] = {
                "sha256": digest(staging / "qualification.json"),
                "bytes": (staging / "qualification.json").stat().st_size,
            }
            atomic_json(
                staging / "archive.json",
                {
                    "status": "VERIFIED_QUALIFICATION_EVIDENCE",
                    "checkpoint_tensors_included": False,
                    "supports_training_resume": False,
                    "original_runs": [str(path) for path in roots],
                    "checkpoint_directories_allocated_bytes": allocated_bytes(
                        tuple(
                            root / stage
                            for root in roots
                            for stage in STAGES
                            if (root / stage).is_dir()
                        )
                    ),
                    "files": inventory,
                },
            )
            for directory, _, _ in os.walk(staging, topdown=False):
                sync_directory(directory)
            staging.rename(output)
            sync_directory(output.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "main-config", "native", "corpus-manifest", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--run", action="append", type=Path, required=True)
    seal(parser.parse_args())


if __name__ == "__main__":
    main()
