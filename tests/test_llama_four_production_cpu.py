"""Four Gloo owners exercising the real corpus, training and evaluation entry points."""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from aspd.multimodel.llama_four.__main__ import parser
from aspd.multimodel.llama_four.data import build_store, write_example
from aspd.multimodel.llama_four.metrics import aggregate
from aspd.multimodel.llama_four.run import run
from aspd.multimodel.llama_four.settings import Settings

TINY = "configs/llama_four_aspd/tiny_cpu.json"
PRODUCTION = "configs/llama_four_aspd/production_100m.json"


def parse_receipt(root, stage):
    (p,) = (root / f"stage-{stage}").glob("step-*")
    return p, json.loads((p / "manifest.json").read_text())


def compare_trees(actual, expected):
    if isinstance(actual, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            compare_trees(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for first, second in zip(actual, expected, strict=True):
            compare_trees(first, second)
    else:
        assert actual == expected


def worker(rank, path):
    root = Path(path)
    original = dist.init_process_group
    calls = 0

    def local_init(backend, **options):
        nonlocal calls
        calls += 1
        return original(
            backend,
            init_method=(root / f"rendezvous-{calls}").as_uri(),
            rank=rank,
            world_size=4,
            **options,
        )

    dist.init_process_group = local_init

    def launch(command, config, out, *flags):
        args = parser().parse_args(
            [
                command,
                "--config",
                str(config),
                "--corpus",
                str(root / "corpus.sqlite"),
                "--output",
                str(out),
                "--execute",
                *flags,
            ]
        )
        run(Settings.read(config), args)

    for dense, sparse in ((2, 1), (1, 4), (1, 1), (2, 4)):
        config = root / f"{dense}-{sparse}.json"
        out = root / f"run-{dense}-{sparse}"
        launch("train", config, out, "--snapshot")
        if rank == 0:
            _, manifest = parse_receipt(out, "b")
            assert manifest["experiment_metadata"]["update"] == dense + sparse
            (saved,) = (out / "snapshots").glob("step-*")
            assert (
                json.loads((saved / "manifest.json").read_text())["experiment_metadata"][
                    "stage_update"
                ]
                == sparse
            )
            report = aggregate(out)
            assert [r["update"] for r in report["validation"] if r["stage"] == "B"][
                -1
            ] == dense + sparse
            assert len(report["training"]) == dense + sparse

    config = root / "2-4.json"
    resumed = root / "resumed"
    launch("train", config, resumed, "--stage-a-only")
    launch("calibrate", config, resumed)
    launch("train", config, resumed, "--max-updates", "0")
    if rank == 0:
        _, zero = parse_receipt(resumed, "b")
        assert zero["experiment_metadata"]["stage_update"] == 0
        assert not (resumed / "snapshots").exists()
    launch("train", config, resumed, "--max-updates", "1", "--snapshot")
    try:
        launch("train", config, resumed, "--deadline-epoch", "1")
    except SystemExit as exc:
        assert exc.code == 75
    else:
        raise AssertionError("Expired deadline must stop recoverably")
    # Simulate a torn append on each rank after a valid interrupted update/checkpoint.
    with (resumed / f"metrics-{rank}.jsonl").open("ab") as stream:
        stream.write(b'{"event":"up')
    launch("train", config, resumed, "--snapshot")
    launch(
        "train", config, resumed, "--snapshot"
    )  # Terminal retry must not duplicate the snapshot.
    _, metadata = parse_receipt(resumed, "b")
    assert metadata["experiment_metadata"]["update"] == 6
    (snapshot,) = (resumed / "snapshots").glob("step-*")
    launch("evaluate", config, resumed)
    launch(
        "evaluate", config, resumed, "--checkpoint", str(snapshot), "--replay-anchors-per-pool", "1"
    )
    if rank != 0:
        return

    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    uninterrupted = root / "run-2-4"
    left, _ = parse_receipt(uninterrupted, "b")
    right, _ = parse_receipt(resumed, "b")
    for owner in range(4):
        local = f"rank-{owner:05d}"
        left_out, right_out = root / "continuous.pt", root / "restart.pt"
        dcp_to_torch_save(left / local / "dcp", left_out)
        dcp_to_torch_save(right / local / "dcp", right_out)
        compare_trees(
            torch.load(left_out, weights_only=True), torch.load(right_out, weights_only=True)
        )
        side_a, side_b = (
            json.loads((item / local / "sidecar.json").read_text()) for item in (left, right)
        )
        assert side_a["runtime_state"]["cursor"] == side_b["runtime_state"]["cursor"]
        assert side_a["scheduler_state"] == side_b["scheduler_state"]
    from aspd.multimodel.llama_four.analysis_export import export
    from aspd.multimodel.llama_four.preflight import compare_runs

    asset = export(Settings.read(config), resumed, snapshot)
    assert asset["exposures"] == 72 and len(asset["physical_instances"]["sports"]) == 56
    assert len(asset["fixed_checkpoint_evaluations"]) == 1
    for model in ("base", "medical", "finance", "sports"):
        replay = asset["fixed_checkpoint_evaluations"][0]["models"][model]["native_replay"]
        assert replay["measured_anchors"] == 2 and replay["mean_kl_native_to_replayed"] >= 0
    assert asset["banks"]["pre"]["delta_range"] == [6, 8]

    verified = compare_runs(Settings.read(config), [uninterrupted, resumed])
    assert verified["accepted_anchors"] == 72 and verified["status"] == "PASS"
    before, after = (aggregate(path) for path in (uninterrupted, resumed))

    def scrub(events):
        return [{k: v for k, v in row.items() if k != "attempt_id"} for row in events]

    for event in ("training", "validation"):
        assert scrub(before[event]) == scrub(after[event])
    assert len(after["evaluations"]) == 2 and not after["incomplete_events"]
    assert len(list((resumed / "interrupted-metrics").glob("*.partial"))) == 4
    assert after["training"][-1]["exposures"] == 72


@pytest.mark.skipif(os.getenv("ASPD_RUN_GLOO") != "1", reason="requires four localhost Gloo owners")
def test_production_entrypoints_stage_ceilings_and_exact_resume(tmp_path):
    write_example(tmp_path / "docs.jsonl")
    build_store(
        tmp_path / "docs.jsonl", tmp_path / "corpus.sqlite", None, Settings.read(TINY), None
    )
    fixture = json.loads(Path(TINY).read_text())
    for dense, sparse in ((2, 1), (1, 4), (1, 1), (2, 4)):
        (tmp_path / f"{dense}-{sparse}.json").write_text(
            json.dumps({**fixture, "warmup_updates": dense, "sparse_updates": sparse})
        )
    assert Settings.read(PRODUCTION).sparse_updates == 12208
    mp.start_processes(worker, args=(str(tmp_path),), nprocs=4, join=True, start_method="fork")
