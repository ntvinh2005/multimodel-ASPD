"""Check the exact Base–Finance trajectory at a bounded or final sparse checkpoint."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.llama_four.gpu_evidence import validate_auxk
from aspd.multimodel.llama_four.journal import scan_records
from aspd.multimodel.llama_four.metrics import aggregate
from aspd.multimodel.llama_four.preflight import matrix_ids
from aspd.multimodel.llama_four.recovery import Recovery
from aspd.multimodel.llama_four.settings import PAIR, Settings, atomic_json


def check(config, root, sparse):
    report = aggregate(root)
    goal = config.warmup_updates + sparse
    trajectory = report["training"]
    if report["incomplete_events"] or [x["update"] for x in trajectory] != list(range(1, goal + 1)):
        raise ValueError("Incomplete or inconsistent pair trajectory")
    final = trajectory[-1]
    if final["stage"] != "B" or final["exposures"] != goal * config.batch:
        raise ValueError("Sparse update or aligned-anchor counters differ")
    heldout = [row for row in report["validation"] if row["stage"] == "B" and row["update"] == goal]
    if len(heldout) != 1 or set(heldout[0]["models"]["finance"]["delta_by_matrix"]) != matrix_ids(
        config
    ):
        raise ValueError("Missing the fixed held-out Delta measurements for the exact checkpoint")
    saved = report["latest_checkpoint_by_owner"]
    receipt = saved["base"]
    if (
        receipt != saved["finance"]
        or receipt["update"] != goal
        or receipt["stage_update"] != sparse
    ):
        raise ValueError("Owners disagree about the intended sparse recovery checkpoint")
    manifest = json.loads((root / "run.json").read_text())
    store = Recovery(root, manifest["identity"], stage="B", model_order=config.model_order)
    path = Path(receipt["path"]).resolve(strict=True)
    if path.parent != (root / "stage-b").resolve():
        raise ValueError("Recovery path belongs to a different run")
    # The two training ranks already verified the hashed tensor shards before emitting the receipt.
    store.manager._validate(path, expected_world_size=2, **manifest["identity"])

    devices = {}
    if sparse == 4:
        for rank, owner in enumerate(config.model_order):
            with (root / f"metrics-{rank}.jsonl").open("rb") as stream:
                rows = [
                    x
                    for x in scan_records(stream, stream.name)
                    if x["attempt_id"] == final["attempt_id"]
                ]
            (device,) = [x for x in rows if x["event"] == "profiling_device"]
            (peaks,) = [x for x in rows if x["event"] == "profiling_high_water"]
            (auxiliaries,) = [x for x in rows if x["event"] == "qualification_auxk"]
            validate_auxk(auxiliaries["cases"], config.components, config.aux_k)
            if (
                "B200" not in device["device_name"]
                or not device["device_uuid"]
                or not 0
                < peaks["allocated_bytes"]
                <= peaks["reserved_bytes"]
                <= 0.85 * device["capacity_bytes"]
            ):
                raise ValueError(f"Insufficient CUDA headroom for {owner}")
            devices[owner] = {**device, "peaks": peaks}
        if len({row["device_uuid"] for row in devices.values()}) != 2:
            raise ValueError("The two owners require distinct GPU devices")
    else:
        milestone = json.loads((root / "milestones" / f"sparse-{sparse:05d}.json").read_text())
        snapshot = milestone["snapshot"]
        if snapshot["snapshot_of"] != receipt["manifest_sha256"]:
            raise ValueError("Final analysis snapshot has a different verified recovery parent")
        model_only = Recovery(
            root, manifest["identity"], stage="B", snapshot=True, model_order=config.model_order
        )
        path = Path(snapshot["path"]).resolve(strict=True)
        if path.parent != (root / "snapshots").resolve() or snapshot != model_only.receipt(path):
            raise ValueError("Final analysis snapshot no longer matches its receipt")
        model_only.manager._validate(path, expected_world_size=2, **manifest["identity"])
    return {
        "status": "VERIFIED",
        "sparse_updates": sparse,
        "accepted_anchors": final["exposures"],
        "recovery": receipt,
        "devices": devices,
        "held_out": heldout[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sparse-updates", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = Settings.read(args.config)
    config.require(PAIR)
    if args.sparse_updates not in (4, config.sparse_updates):
        raise ValueError("Check either the bounded four-update stage or the final milestone")
    atomic_json(args.output, check(config, args.run_dir, args.sparse_updates))


if __name__ == "__main__":
    main()
