from __future__ import annotations

import json
from hashlib import sha256

import pytest

from aspd.multimodel.cli import experiment_c_source_mix as mix
from aspd.multimodel.v3 import experiment_c_admission as admission
from aspd.multimodel.v3.experiment_c import ExperimentC
from aspd.multimodel.v3.experiment_c_admission import validate_related_order_pilot


def row(source, anchors, identity):
    return (
        json.dumps(
            {
                "domain": "related",
                "split": "train",
                "source_group": source,
                "accepted_anchors": anchors,
                "id": identity,
            }
        ).encode()
        + b"\n"
    )


def test_interleaving_conserves_exact_rows_and_each_source_order():
    docs = [
        mix.Document.load(row(source, size, i))
        for i, (source, size) in enumerate(
            (
                (mix.PILE, 3),
                (mix.PILE, 4),
                (mix.WIKIMEDIA, 7),
                (mix.WIKIMEDIA, 4),
                (mix.WIKIMEDIA, 3),
            )
        )
    ]
    ordered = mix.interleave(docs)
    assert ordered != docs
    assert ordered == mix.interleave(docs)
    for src in (mix.PILE, mix.WIKIMEDIA):
        assert [d.raw for d in ordered if d.source == src] == [
            d.raw for d in docs if d.source == src
        ]


def test_control_extends_exact_prefix_with_only_pile_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, "PILOT_RELATED", 7)
    old = row(mix.PILE, 3, "p0") + row(mix.WIKIMEDIA, 4, "w0")
    chosen = row(mix.PILE, 5, "p1")
    extension = row(mix.WIKIMEDIA, 9, "w1") + chosen + row(mix.PILE, 4, "p2")

    def save(name, raw):
        path = tmp_path / name
        path.write_bytes(raw)
        return {"path": str(path), "bytes": len(raw), "sha256": sha256(raw).hexdigest()}

    base = save("base.jsonl", old)
    expanded = save("expanded.jsonl", old + extension)
    original, extra = mix.inputs(
        {"candidate_document_streams": {"related": base}},
        {
            "candidate_document_streams": {"related": expanded},
            "preserved_corpus_prefix": {"streams": {"related": base}},
        },
    )
    assert b"".join(d.raw for d in original) == old
    assert [d.raw for d in extra] == [chosen]
    (tmp_path / "expanded.jsonl").write_bytes(old.replace(b"p0", b"px") + extension)
    with pytest.raises(PermissionError, match="changed an original byte"):
        mix.inputs(
            {"candidate_document_streams": {"related": base}},
            {
                "candidate_document_streams": {"related": expanded},
                "preserved_corpus_prefix": {"streams": {"related": base}},
            },
        )


def test_variant_is_admitted_only_with_its_common_general_order_and_10m_ceiling():
    general_sha = "1" * 64
    data = {
        "general_stream": {"sha256": general_sha},
        "related_order_pilot": {
            "arm": "pile_control",
            "shared_general_stream_sha256": general_sha,
            "maximum_optimizer_steps": 1221,
        },
    }
    validate_related_order_pilot(data, stage="pilot", steps=1221)
    with pytest.raises(PermissionError, match="pinned 10M"):
        validate_related_order_pilot(data, stage="production", steps=3052)
    data["general_stream"]["sha256"] = "2" * 64
    with pytest.raises(PermissionError, match="pinned 10M"):
        validate_related_order_pilot(data, stage="pilot", steps=1221)


def test_storage_override_requires_explicit_stage_receipt_for_pilot(tmp_path, monkeypatch):
    spec = ExperimentC.load(mix.Path("configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml"))
    general_sha, commit = "1" * 64, "2" * 40
    data = {
        "general_stream": {"sha256": general_sha},
        "related_order_pilot": {
            "arm": "interleaved",
            "shared_general_stream_sha256": general_sha,
            "maximum_optimizer_steps": 1221,
        },
    }
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(data))
    evidence = {"dataset": mix.reference(path)}
    authorization = {
        "experiment": spec.experiment_family,
        "git_sha": commit,
        "scientific_configuration_sha256": spec.fingerprint(),
        "selected_layers": list(spec.selected_layers),
        "runtime": {"gpu_class": "b200", "gpu_count": 2, "world_size": 2},
        "stage": "preflight",
        "evidence": evidence,
        "authorized_exposures": 4 * 8192,
        "project_storage_ceiling_bytes": 1_150_000_000_000,
    }
    admitted = []
    monkeypatch.setattr(admission, "validate_evidence", lambda *_, **kw: admitted.append(kw))

    def check():
        spec.training_admission(
            "preflight", authorization, git_sha=commit, config_sha=spec.fingerprint(),
            evidence=evidence, steps=4,
        )

    check()
    assert admitted[0]["authorized_storage_ceiling"] == 1_150_000_000_000
    del data["related_order_pilot"]
    path.write_text(json.dumps(data))
    evidence["dataset"] = mix.reference(path)
    with pytest.raises(PermissionError, match="stage-bound authorization"):
        check()
