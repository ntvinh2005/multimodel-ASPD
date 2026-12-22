import argparse
import fcntl
import json
from pathlib import Path

import pytest

from aspd.multimodel.llama_four.settings import digest
from scripts import seal_experiment_f_qualification as archive


def make_run(root, identity):
    checkpoint = root / "stage-b/step-000000006"
    names = [".writer.lock", "calibration.json", "effective-weights.json", "attempts/start.json"]
    names += [f"metrics-{rank}.jsonl" for rank in range(4)]
    names += [f"stage-b/step-000000006/{name}" for name in ("COMPLETE", "manifest.json")]
    names += [
        f"stage-b/step-000000006/rank-{rank:05d}/{name}"
        for rank in range(4)
        for name in ("sidecar.json", "payload_sha256.json", "dcp/.metadata", "dcp/__0_0.distcp")
    ]
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (root / "run.json").write_text(json.dumps({"identity": identity}))
    incomplete = checkpoint.with_name(".step-000000007.incomplete")
    incomplete.mkdir()
    (incomplete / "manifest.json").write_text("interrupted")


def test_qualification_seal_keeps_receipts_and_omits_tensor_payloads(tmp_path, monkeypatch):
    config = Path("configs/llama_four_aspd/reduced_gpu_smoke.json")
    main_config = Path("configs/llama_four_aspd/experiment_f/main100m_exploratory.json")
    source = Path("configs/multimodel/llama_four_em_screen.json")
    corpus, native = (tmp_path / name for name in ("corpus.json", "native.json"))
    for path in (corpus, native):
        path.write_text("{}")
    identity = {"dataset_manifest_sha256": digest(corpus), "config_file_sha256": digest(config)}
    roots = [tmp_path / name for name in ("continuous", "restart")]
    for root in roots:
        make_run(root, identity)
    receipt = {
        "identity": identity,
        "source_manifest_sha256": digest(source),
        "execution_sha256": "test",
        "models": {},
        "merged_weights_sha256": {},
    }
    checked = []
    monkeypatch.setattr(archive, "qualification_receipt", lambda *_: receipt)
    monkeypatch.setattr(archive, "validate_gpu", lambda *_, **values: checked.append(values))
    output = tmp_path / "sealed"
    args = argparse.Namespace(
        config=config,
        main_config=main_config,
        corpus_manifest=corpus,
        native=native,
        run=roots,
        output=output,
    )
    archive.seal(args)
    assert checked[0]["margin"] == 0.15
    assert json.loads((output / "qualification.json").read_text()) == receipt
    index = json.loads((output / "archive.json").read_text())
    assert not index["supports_training_resume"]
    assert index["checkpoint_directories_allocated_bytes"] > 0
    assert not list(output.rglob("*.distcp"))
    assert not list(output.rglob("COMPLETE"))
    assert not list(output.rglob("*incomplete*"))
    assert len(list(output.rglob("original-completion-marker.json"))) == 2
    assert len(list(output.rglob("metrics-*.jsonl"))) == 8
    for name, record in index["files"].items():
        assert digest(output / name) == record["sha256"]
    assert len(list(roots[0].rglob("*.distcp"))) == 4
    with pytest.raises(ValueError, match="new archive"):
        archive.seal(args)
    args.output = tmp_path / "busy"
    with (roots[0] / ".writer.lock").open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            archive.seal(args)
    assert not args.output.exists()
    corpus.write_text('{"changed": true}')
    args.output = tmp_path / "bad"
    with pytest.raises(ValueError, match="Corpus manifest"):
        archive.seal(args)
    assert not args.output.exists()
