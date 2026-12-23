import json
import os
from io import StringIO
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from aspd.multimodel.llama_four.__main__ import parser
from aspd.multimodel.llama_four.data import build_store, write_example
from aspd.multimodel.llama_four.metrics import aggregate
from aspd.multimodel.llama_four.preflight import compare_runs
from aspd.multimodel.llama_four.run import run
from aspd.multimodel.llama_four.settings import PAIR_CPU, PAIR_ORDER, Settings
from aspd.multimodel.llama_four.trainer import energy_weights, joint_inverse
from aspd.multimodel.v3.llama_four import joint_latent, reference_star_delta
from tests.test_llama_four_production_cpu import compare_trees, parse_receipt


def test_wikitext_exclusions_apply_to_entire_article():
    from scripts.prepare_pair_wikitext import extract

    source = [
        " = Excluded = ",
        "A reserved",
        "example continues " + "context " * 400,
        " = Included = ",
        " ".join(f"word{i}" for i in range(400)),
        " = = Section = = ",
        " ".join(f"detail{i}" for i in range(30)),
    ]
    output = StringIO()
    result = extract(source, output, {"reserved example"}, 430)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert result["excluded"] == 1 and len(rows) == 2
    assert {row["parent_document_id"] for row in rows} == {"enwiki:included"}
    assert [r["segment_id"] for r in rows] == ["words-000000000", "words-000000350"]
    assert rows[0]["text"].endswith("word349") and rows[1]["text"].startswith("word350")


def test_pair_mean_contrast_and_delta_weights():
    views = {
        "base": torch.tensor([[2.0, 4.0]], dtype=torch.float64),
        "finance": torch.tensor([[6.0, -2.0]], dtype=torch.float64),
    }
    latent = joint_latent(views, PAIR_ORDER)
    assert torch.equal(latent, torch.tensor([[4.0, 1.0, 4.0, -6.0]], dtype=torch.float64))
    compare_trees(joint_inverse(latent, PAIR_ORDER), views)
    bank = {"q": "pre", "v": "pre", "o": "mid", "up": "mid"}
    actual = energy_weights(
        {"finance": {"q": 1.0, "v": 4.0, "o": 2.0, "up": 0.0}},
        bank,
        model_order=PAIR_ORDER,
    )["finance"]
    assert actual == {"q": 0.25, "v": 0.25, "o": 0.5, "up": 0.0}


def pair_worker(rank, directory):
    from tests.loopback_f import backend as local_backend

    root = Path(directory)
    calls = 0
    original = dist.init_process_group

    def local_init(backend, **kw):
        nonlocal calls
        calls += 1
        return original(
            local_backend(),
            rank=rank,
            world_size=2,
            init_method=(root / f"rendezvous-{calls}").as_uri(),
            **kw,
        )

    dist.init_process_group = local_init
    local_init("gloo")
    try:
        value = torch.tensor([[[2.0 if rank == 0 else 6.0]]], requires_grad=True)
        valid = torch.ones((1, 1), dtype=torch.bool)
        target = torch.ones_like(value) if rank else None
        loss = reference_star_delta(value, target, valid, 4.0, 0.5, owner_count=2)
        (gradient,) = torch.autograd.grad(loss, (value,))
        assert loss.item() == pytest.approx(1.125, abs=1e-6)
        assert gradient.item() == pytest.approx(0.75 if rank else -0.75, abs=1e-6)
    finally:
        dist.destroy_process_group()

    config = root / "pair.json"
    settings = Settings.read(config)

    def launch(command, name, *flags):
        args = parser().parse_args(
            [
                command,
                "--config",
                str(config),
                "--corpus",
                str(root / "corpus.sqlite"),
                "--output",
                str(root / name),
                "--execute",
                *flags,
            ]
        )
        run(settings, args)

    launch("train", "continuous", "--snapshot")
    launch("train", "restart", "--stage-a-only")
    launch("calibrate", "restart")
    launch("train", "restart", "--max-updates", "1")
    launch("train", "restart", "--snapshot")
    if rank != 0:
        return

    terminal = [parse_receipt(root / name, "b")[0] for name in ("continuous", "restart")]
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    for owner in range(2):
        files = [root / f"state-{owner}-{i}.pt" for i in range(2)]
        for source, destination in zip(terminal, files, strict=True):
            dcp_to_torch_save(source / f"rank-{owner:05d}/dcp", destination)
        compare_trees(*(torch.load(path, weights_only=True) for path in files))
    report = aggregate(root / "restart")
    assert list(report["training"][-1]["models"]) == list(PAIR_ORDER)
    assert len(report["validation"][-1]["models"]["finance"]["delta_by_matrix"]) == 56
    assert compare_runs(settings, [root / "continuous", root / "restart"])["status"] == "PASS"


@pytest.mark.skipif(os.getenv("ASPD_RUN_GLOO") != "1", reason="requires local Gloo")
def test_pair_gloo_production_entrypoints_and_exact_resume(tmp_path):
    fixture = json.loads(Path("configs/llama_four_aspd/tiny_cpu.json").read_text())
    fixture.update(protocol=PAIR_CPU, warmup_updates=2, sparse_updates=4)
    config = tmp_path / "pair.json"
    config.write_text(json.dumps(fixture))
    write_example(tmp_path / "docs.jsonl")
    build_store(
        tmp_path / "docs.jsonl", tmp_path / "corpus.sqlite", None, Settings.read(config), None
    )
    mp.start_processes(pair_worker, args=(str(tmp_path),), nprocs=2, join=True, start_method="fork")


def test_100m_extension_preserves_scientific_settings():
    from dataclasses import replace

    from scripts.llama_pair_aspd.continue_run import check_budget_change

    configs = Path("configs/llama_four_aspd/experiment_f")
    old = Settings.read(configs / "base_finance_10m_exploratory.json")
    new = Settings.read(configs / "base_finance_100m_continuation.json")
    check_budget_change(old, new)
    assert new.sparse_updates * new.batch == 100_007_936
    with pytest.raises(ValueError, match="verified pair budget"):
        check_budget_change(old, replace(new, rank_one_lr=1e-3))


def test_continuation_rejects_changed_prefix(tmp_path):
    import sqlite3
    from types import SimpleNamespace

    from scripts.llama_pair_aspd.continue_run import require_prefix

    old = tmp_path / "prior.sqlite"
    schema = "CREATE TABLE docs(uid, parent, ordinal, split, domain, count, payload)"
    row = ("uid", "parent", 0, "train", "general", 4, "content")
    with sqlite3.connect(old) as prior:
        prior.execute(schema)
        prior.execute("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)", row)
    with sqlite3.connect(":memory:", uri=True) as enlarged:
        enlarged.execute(schema)
        enlarged.execute("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)", row)
        enlarged.execute(
            "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("other", "new", 1, "train", "general", 9, "addition"),
        )
        enlarged.commit()
        assert (
            require_prefix(
                SimpleNamespace(manifest={}), SimpleNamespace(manifest={}, store=enlarged), old
            )
            == 1
        )
        enlarged.execute("UPDATE docs SET payload='changed' WHERE uid='uid'")
        enlarged.commit()
        with pytest.raises(ValueError, match="immutable prefix"):
            require_prefix(
                SimpleNamespace(manifest={}), SimpleNamespace(manifest={}, store=enlarged), old
            )


def test_relinked_checkpoint_keeps_optimizer_cursor_and_rng_payloads(tmp_path):
    from aspd.multimodel.llama_four.settings import digest
    from scripts.llama_pair_aspd.continue_run import relink_checkpoint

    src = tmp_path / "previous" / "step-000001349"
    rank = src / "rank-00000"
    (rank / "dcp").mkdir(parents=True)
    payload = rank / "dcp" / "payload.distcp"
    payload.write_bytes(b"exact tensor and optimizer state")
    state = {
        "runtime_state": {"cursor": {"exposures": 11051008}},
        "scheduler_state": {"last_epoch": 1221},
        "rng": {"seed": 7},
        "config_file_sha256": "old",
    }
    sidecar = rank / "sidecar.json"
    sidecar.write_text(json.dumps(state))
    manifest = src / "manifest.json"
    manifest.write_text(json.dumps({"rank_sidecar_sha256": {"rank-00000": digest(sidecar)}}))
    original = digest(manifest)
    copied = relink_checkpoint(src, tmp_path / "new", {"config_file_sha256": "new"})
    rebound_rank = copied / rank.name
    assert digest(manifest) == original and json.loads(sidecar.read_text()) == state
    assert json.loads((rebound_rank / "sidecar.json").read_text()) == (
        state | {"config_file_sha256": "new"}
    )
    assert os.path.samefile(payload, rebound_rank / "dcp" / payload.name)
    assert json.loads((copied / "COMPLETE").read_text())["manifest_sha256"] == digest(
        copied / "manifest.json"
    )
