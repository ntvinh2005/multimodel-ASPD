"""Four Gloo owners exercising the real corpus, training and evaluation entry points."""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from aspd.multimodel.llama_four.__main__ import parser
from aspd.multimodel.llama_four.data import Corpus, build_store, write_example
from aspd.multimodel.llama_four.metrics import aggregate
from aspd.multimodel.llama_four.run import run
from aspd.multimodel.llama_four.settings import Settings

TINY = "configs/llama_four_aspd/legacy_partitioned/tiny_cpu.json"
UNIFIED_TINY = "configs/llama_four_aspd/tiny_cpu.json"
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


def worker(rank, path, unified):
    root = Path(path)
    original = dist.init_process_group
    calls = 0

    def local_init(backend, **options):
        nonlocal calls
        calls += 1
        from tests.loopback_f import backend as local_backend

        return original(
            local_backend(),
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

    from aspd.multimodel.llama_four.run import collective_guard, verify_calibration

    local_init("gloo")
    try:

        def one_bad_owner():
            if rank == 2:
                raise ValueError("fixture owner failed")

        with pytest.raises(RuntimeError, match="fixture owner failed"):
            collective_guard(one_bad_owner)
    finally:
        dist.destroy_process_group()

    for dense, sparse in ((2, 1), (1, 4), (1, 1), (2, 4)):
        config = root / f"{dense}-{sparse}.json"
        out = root / f"run-{dense}-{sparse}"
        launch("train", config, out, "--snapshot")
        if rank == 0:
            _, manifest = parse_receipt(out, "b")
            assert manifest["experiment_metadata"]["update"] == dense + sparse
            saved = sorted((out / "snapshots").glob("step-*"))[-1]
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
    if not unified:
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
    retained = sorted((resumed / "snapshots").glob("step-*"))
    assert len(retained) == 2
    early, snapshot = retained
    if rank == 0:
        from aspd.multimodel.llama_four.analysis_export import export

        with pytest.raises(ValueError, match="No complete evaluation"):
            export(Settings.read(config), resumed, early)
        assert (
            export(Settings.read(config), resumed, early, metadata_only=True)["measurement_status"]
            == "UNMEASURED"
        )
        for step in (2, 4):
            entry = json.loads((resumed / "milestones" / f"sparse-{step:05d}.json").read_text())
            assert entry["sparse_updates"] == step and entry["total_updates"] == step + 2
            assert (
                entry["total_exposures"] == (step + 2) * 12
                and entry["snapshot"]["snapshot_of"] == entry["recovery"]["manifest_sha256"]
            )
    if unified:
        assert not (resumed / "calibration.json").exists()
        with pytest.raises(ValueError, match="historical partitioned baseline"):
            launch("calibrate", config, resumed)
        incompatible = root / "incompatible.json"
        if rank == 0:
            values = json.loads(config.read_text())
            values.pop("top_k")
            values.update(objective_variant="partitioned_dualk_delta_v1", shared_k=2, delta_k=1)
            incompatible.write_text(json.dumps(values))
        local_init("gloo")
        dist.barrier()
        dist.destroy_process_group()
        with pytest.raises(RuntimeError, match="different inputs"):
            launch("train", incompatible, resumed)
    else:
        ident = json.loads((resumed / "run.json").read_text())["identity"]
        predecessor, _ = parse_receipt(resumed, "a")
        verified_cal = verify_calibration(resumed, ident, predecessor, Settings.read(config))
        with pytest.raises(ValueError, match="Stale Delta calibration"):
            verify_calibration(
                resumed, ident, predecessor, Settings.read(config), {"changed": verified_cal}
            )
    launch("evaluate", config, resumed)
    launch(
        "evaluate", config, resumed, "--checkpoint", str(snapshot), "--replay-anchors-per-pool", "1"
    )
    from unittest.mock import patch

    from aspd.multimodel.llama_four.run import Walltime
    from aspd.multimodel.llama_four.trainer import Owner

    timed = root / "timed"
    launch("train", config, timed, "--stage-a-only")
    if not unified:
        launch("calibrate", config, timed)
    finish_update = Owner.finish_update
    sparse_updates = 0

    def count_updates(owner, optimizer, stage, **options):
        nonlocal sparse_updates
        result = finish_update(owner, optimizer, stage, **options)
        sparse_updates += stage == "B"
        return result

    def remaining_time(walltime, seconds):
        # The next compute-and-validation slot cannot fit, but a verified write can.
        return sparse_updates < 3 or seconds <= walltime.write

    with (
        patch.object(Owner, "finish_update", count_updates),
        patch.object(Walltime, "permits", remaining_time),
        pytest.raises(SystemExit) as interrupted,
    ):
        launch("train", config, timed)
    assert interrupted.value.code == 75
    if rank == 0:
        stopped_path, stopped = parse_receipt(timed, "b")
        assert stopped["experiment_metadata"]["stage_update"] == 3
        assert [row["update"] for row in aggregate(timed)["validation"]] == [2, 4]
        assert (stopped_path / "COMPLETE").exists()
    launch("train", config, timed, "--snapshot")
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
    for evaluation in aggregate(resumed)["evaluations"]:
        if unified:
            assert evaluation["factor_gradient_probes"] == []
            for model in ("medical", "finance", "sports"):
                assert len(evaluation["models"][model]["full_dictionary_delta_by_matrix"]) == 56
        else:
            assert (
                len(evaluation["factor_gradient_probes"]) == Settings.read(config).validation_pools
            )
            assert all("calibrated_raw_ratio" in p for p in evaluation["factor_gradient_probes"])
        for metrics in evaluation["models"].values():
            assert set(metrics["heldout_uab_by_bank"]) == {"pre", "mid"}
            assert len(metrics["factor_gradient_by_matrix"]) == (0 if unified else 56)
    for model in ("base", "medical", "finance", "sports"):
        replay = asset["fixed_checkpoint_evaluations"][0]["models"][model]["native_replay"]
        assert replay["measured_anchors"] == 2 and replay["mean_kl_native_to_replayed"] >= 0
    if unified:
        assert asset["banks"]["pre"]["component_range"] == [0, 8]
        assert "shared_range" not in asset["banks"]["pre"] and "calibration" not in asset
        for metrics in asset["fixed_checkpoint_evaluations"][0]["models"].values():
            matrices = metrics["internal_energy_by_matrix"]
            assert len(matrices) == 56
            first = next(iter(matrices.values()))[0]["component_norms"]["samples"][0]
            assert 0 <= first["component"] < 8 and first["activation_amplitude"] > 0
    else:
        assert asset["banks"]["pre"]["delta_range"] == [6, 8]

    verified = compare_runs(Settings.read(config), [uninterrupted, resumed])
    assert verified["accepted_anchors"] == 72 and verified["status"] == "PASS"
    after_walltime = compare_runs(Settings.read(config), [uninterrupted, timed])
    assert after_walltime["trajectory_sha256"] == verified["trajectory_sha256"]
    assert after_walltime["accepted_anchors"] == 72
    before, after = (aggregate(path) for path in (uninterrupted, resumed))

    def scrub(events):
        return [{k: v for k, v in row.items() if k != "attempt_id"} for row in events]

    for event in ("training", "validation"):
        assert scrub(before[event]) == scrub(after[event])
    assert len(after["evaluations"]) == 2 and not after["incomplete_events"]
    assert len(list((resumed / "interrupted-metrics").glob("*.partial"))) == 4
    assert after["training"][-1]["exposures"] == 72


@pytest.mark.skipif(os.getenv("ASPD_RUN_GLOO") != "1", reason="requires four localhost Gloo owners")
@pytest.mark.parametrize("config_path", (TINY, UNIFIED_TINY), ids=("partitioned", "unified"))
def test_production_entrypoints_stage_ceilings_and_exact_resume(tmp_path, config_path):
    write_example(tmp_path / "docs.jsonl")
    build_store(
        tmp_path / "docs.jsonl", tmp_path / "corpus.sqlite", None, Settings.read(config_path), None
    )
    fixture = json.loads(Path(config_path).read_text())
    for dense, sparse in ((2, 1), (1, 4), (1, 1), (2, 4)):
        (tmp_path / f"{dense}-{sparse}.json").write_text(
            json.dumps(
                {
                    **fixture,
                    "warmup_updates": dense,
                    "sparse_updates": sparse,
                    **(
                        {
                            "milestones": [2, 4],
                            "retained_snapshots": [2, 4],
                            "checkpoint_every": 2,
                            "validation_every": 4,
                        }
                        if (dense, sparse) == (2, 4)
                        else {}
                    ),
                }
            )
        )
    assert Settings.read(PRODUCTION).sparse_updates == 12208
    mp.start_processes(
        worker,
        args=(str(tmp_path), Settings.read(config_path).unified),
        nprocs=4,
        join=True,
        start_method="spawn" if os.name == "nt" else "fork",
    )


def test_cursor_cannot_reset_domain_positions_while_preserving_exposures(tmp_path):
    raw, database = (tmp_path / n for n in ("raw.jsonl", "corpus.sqlite"))
    config = Settings.read(TINY)
    write_example(raw)
    build_store(raw, database, None, config, None)
    corpus = Corpus(database, config)
    try:
        reader = corpus.reader("train")
        reader.pool(config.pool)
        cursor = reader.state()
        resumed = corpus.reader("train", cursor)
        assert resumed.pool(config.pool)[1] == reader.pool(config.pool)[1]
        cursor["positions"] = dict.fromkeys(cursor["positions"], [0, 0])
        with pytest.raises(ValueError, match="cursor does not match exposure count"):
            corpus.reader("train", cursor)
    finally:
        corpus.close()
