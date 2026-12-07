"""Retain the terminal model tensors and release full-resume checkpoints after completion."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from torch.distributed.checkpoint import FileSystemReader

from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.layer_masking import (
    HISTORICAL_BASELINE_SHA256,
    MILESTONE_STEPS,
    PRODUCTION_STORAGE_MODE,
    LayerMaskingRun,
    file_sha,
)


def complete_manifest(path: Path) -> dict:
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_text())
    if data["status"] != "COMPLETE" or json.loads((path / "COMPLETE").read_text())[
        "manifest_sha256"
    ] != file_sha(manifest):
        raise ValueError(f"invalid COMPLETE seal for {path}")
    return data


def _link_model_dcp(source: Path, output: Path, final_path: Path) -> None:
    metadata = FileSystemReader(source).read_metadata()
    keys = {key for key in metadata.state_dict_metadata if key.startswith("model.")}
    if not keys or not set(metadata.state_dict_metadata) - keys:
        raise ValueError("expected both model and optimizer in the source checkpoint")
    filenames = defaultdict(set)
    for index, entry in metadata.storage_data.items():
        if Path(entry.relative_path).name != entry.relative_path:
            raise ValueError("unexpected DCP shard path")
        filenames[entry.relative_path].add(index.fqn in keys)
    if any(len(classes) != 1 for classes in filenames.values()):
        raise ValueError("model and optimizer share a DCP shard, cannot isolate it by hardlink")
    storage = {index: entry for index, entry in metadata.storage_data.items() if index.fqn in keys}
    if {index.fqn for index in storage} != keys:
        raise ValueError("model shard coverage is incomplete")
    output.mkdir()
    for filename in sorted({entry.relative_path for entry in storage.values()}):
        payload = source / filename
        if not payload.is_file() or payload.is_symlink():
            raise ValueError(f"missing or nonregular model shard {payload}")
        os.link(payload, output / filename)
    compact = replace(
        metadata,
        state_dict_metadata={key: metadata.state_dict_metadata[key] for key in sorted(keys)},
        planner_data={key: metadata.planner_data[key] for key in sorted(keys)},
        storage_data=storage,
        storage_meta=replace(metadata.storage_meta, checkpoint_id=final_path, load_id=None),
    )
    with (output / ".metadata").open("xb") as stream:
        pickle.dump(compact, stream)
        stream.flush()
        os.fsync(stream.fileno())
    reloaded = FileSystemReader(output).read_metadata()
    if reloaded.state_dict_metadata != compact.state_dict_metadata:
        raise ValueError("model-only DCP metadata did not round trip")
    for entry in reloaded.storage_data.values():
        original = source / entry.relative_path
        linked = output / entry.relative_path
        if not original.samefile(linked) or entry.offset + entry.length > linked.stat().st_size:
            raise ValueError("model-only shard is not the original tensor storage")


def retain_model_only(source: Path, output: Path) -> dict:
    manifest = complete_manifest(source)
    source_sha = file_sha(source / "manifest.json")
    if output.exists():
        existing = complete_manifest(output)
        if existing.get("source_checkpoint_manifest_sha256") != source_sha:
            raise ValueError("preexisting weights came from a different checkpoint")
        return existing
    partial = output.with_name(f".{output.name}.incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir()
    try:
        sidecar_digests, dcp_digests = {}, {}
        for rank in range(manifest["world_size"]):
            label = f"rank-{rank:05d}"
            src, dst = source / label, partial / label
            if (
                file_sha(src / "sidecar.json") != manifest["rank_sidecar_sha256"][label]
                or file_sha(src / "dcp" / ".metadata")
                != manifest["rank_dcp_metadata_sha256"][label]
            ):
                raise ValueError(f"source metadata failed its seal at {label}")
            dst.mkdir()
            _link_model_dcp(src / "dcp", dst / "dcp", output / label / "dcp")
            sidecar = json.loads((src / "sidecar.json").read_text())
            sidecar.pop("rng", None)
            sidecar.pop("scheduler_state", None)
            for key in ("stream", "prefetched_pool"):
                sidecar["runtime_state"].pop(key, None)
            write_json_immutable(dst / "sidecar.json", sidecar)
            sidecar_digests[label] = file_sha(dst / "sidecar.json")
            dcp_digests[label] = file_sha(dst / "dcp" / ".metadata")
        files = [f for f in partial.rglob("*") if f.is_file()]
        compact = {
            **manifest,
            "checkpoint_kind": "model_only",
            "optimizer_state_included": False,
            "source_checkpoint_manifest_sha256": source_sha,
            "rank_sidecar_sha256": sidecar_digests,
            "rank_dcp_metadata_sha256": dcp_digests,
            "recovery_database_bytes": {},
            "recovery_database_sha256": {},
            "file_count_before_manifest": len(files),
            "bytes_before_manifest": sum(f.stat().st_size for f in files),
        }
        write_json_immutable(partial / "manifest.json", compact)
        write_json_immutable(
            partial / "COMPLETE", {"manifest_sha256": file_sha(partial / "manifest.json")}
        )
        os.rename(partial, output)
        fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return complete_manifest(output)


def ordered_steps(metrics_file: Path) -> dict[int, str]:
    steps = {}
    with metrics_file.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = int(row["step"])
            digest = row["ordered_anchor_ids_sha256"]
            if (
                row["accepted_exposures"] != step * 8192
                or row["unique_anchors"] != step * 8192
                or row["repeated_exposures"] != 0
                or steps.setdefault(step, digest) != digest
            ):
                raise ValueError("training anchor ledger is inconsistent")
    if sorted(steps) != list(range(1, MILESTONE_STEPS[-1] + 1)):
        raise ValueError("training anchor ledger is incomplete")
    return steps


def finalize(run: LayerMaskingRun, git_sha: str) -> dict:
    root = run.run_dir("main")
    report = json.loads((root / "benchmark_report.json").read_text())
    identity = json.loads((root / "run_manifest.json").read_text())
    step = MILESTONE_STEPS[-1]
    historical_sha = HISTORICAL_BASELINE_SHA256 if run.historical_baseline else None
    if (
        report["status"] != "PASS"
        or report["optimizer_steps"] != step
        or report["accepted_exposures"] != step * 8192
        or report["git_sha"] != git_sha
        or identity["git_sha"] != git_sha
        or identity.get("production_storage_mode") != PRODUCTION_STORAGE_MODE
        or identity.get("stochastic_layer_masking") != run.metadata()
        or identity.get("historical_b0_diagnostic_sha256") != historical_sha
    ):
        raise ValueError("finalization requires the authorized completed 100M training run")
    steps = ordered_steps(root / "metrics.jsonl")
    if run.arm == "B1" and not run.historical_baseline:
        predecessor = root.parent / "B0"
        baseline = json.loads((predecessor / "run_manifest.json").read_text())
        if (
            any(
                baseline[k] != identity[k]
                for k in (
                    "initial_common_state_by_rank",
                    "dataset_manifest_sha256",
                    "runtime_fingerprint",
                    "hardware",
                )
            )
            or ordered_steps(predecessor / "metrics.jsonl") != steps
        ):
            raise ValueError(
                "the production arms do not share initialization or exact anchor order"
            )
    source = root / "checkpoints" / f"step-{step:09d}"
    weights = root / "weights" / source.name
    expected = report["checkpoint_manifest"]
    if Path(report["checkpoint_path"]) != source:
        raise ValueError("final report points outside its authorized checkpoint namespace")
    if source.is_dir():
        if complete_manifest(source) != expected:
            raise ValueError("final report does not match the sealed full checkpoint")
        compact = retain_model_only(source, weights)
    else:
        # An interruption during rolling cleanup can be resumed from the durable weights seal.
        compact = complete_manifest(weights)
    if (
        compact.get("checkpoint_kind") != "model_only"
        or compact["step"] != step
        or compact["experiment_metadata"] != expected["experiment_metadata"]
    ):
        raise ValueError("final weights disagree with the completed run")
    for marker in sorted((root / "checkpoints").glob("step-*/COMPLETE")):
        checkpoint = marker.parent
        previous = complete_manifest(checkpoint)
        if (
            checkpoint.is_symlink()
            or previous["experiment_metadata"].get("stochastic_layer_masking") != run.metadata()
        ):
            raise ValueError("refusing to reclaim a foreign experiment checkpoint")
        shutil.rmtree(checkpoint)
    receipt = {
        "status": "PASS",
        "arm": run.arm,
        "source_git_sha": git_sha,
        "optimizer_steps": step,
        "accepted_exposures": step * 8192,
        "matched_production_anchor_steps": (
            step if run.arm == "B1" and not run.historical_baseline else None
        ),
        **({"historical_b0_diagnostic_sha256": historical_sha} if historical_sha else {}),
        "weights_path": str(weights),
        "weights_manifest_sha256": file_sha(weights / "manifest.json"),
        "source_checkpoint_manifest_sha256": compact["source_checkpoint_manifest_sha256"],
        "removed_full_checkpoints": True,
    }
    receipt_path = root / "FINAL_WEIGHTS.json"
    if receipt_path.exists():
        if json.loads(receipt_path.read_text()) != receipt:
            raise ValueError("existing final-weights receipt does not match")
    else:
        write_json_immutable(receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("B0", "B1"))
    parser.add_argument("--source-git-sha", required=True)
    parser.add_argument("--historical-baseline", type=Path)
    args = parser.parse_args()
    run = LayerMaskingRun.load(
        args.config, args.base_config, args.arm, historical_baseline=args.historical_baseline
    )
    print(json.dumps(finalize(run, args.source_git_sha), sort_keys=True))


if __name__ == "__main__":
    main()
