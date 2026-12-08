from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from aspd.multimodel.cli.experiment_c_inference import IndependentTopK, prompt_seed
from aspd.multimodel.cli.experiment_c_localization import select_weights, weight_groups
from aspd.multimodel.v3.experiment_c import ExperimentC, resource_projection, sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef, validate_evidence
from aspd.multimodel.v3.experiment_c_native import recovery, splice_messages
from aspd.multimodel.v3.experiment_c_population import behavioral_population, contrastive_population
from aspd.multimodel.v3.experiment_c_training import ManifestDocuments, TrainingBridge

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml"
)


def test_population_and_sampling_identity():
    data = behavioral_population()
    assert len(data) == 800
    assert len({row["family"] for row in data}) == 100
    assert len({prompt_seed(row["prompt_id"], 0, 42) for row in data}) == 800
    assert sum(row["sensitivity"] for row in data) == 20
    assert len(contrastive_population("localization_discovery")) == 100
    sampler = IndependentTopK(torch.tensor([[0.01], [0.99]]), top_k=2, prompt_width=4)
    logits = torch.tensor([[9.0, 8.0, 1.0], [9.0, 8.0, 1.0]])
    assert sampler(torch.zeros(2, 4, dtype=torch.long), logits).argmax(-1).tolist() == [0, 1]


def test_all_layer_windows_are_joint_and_projection_groups_are_physical():
    groups = weight_groups()
    windows = {k: v for k, v in groups.items() if len(k) == 9 and k.startswith("window_")}
    assert len(windows) == 9
    layers = {f"model.layers.{i}.q_proj.weight": torch.tensor(i) for i in range(16)}
    selected = select_weights(layers, windows["window_08"])
    assert [int(t) for t in selected.values()] == list(range(8, 16))
    with pytest.raises(ValueError, match="Missing native physical path"):
        select_weights(layers, ("model.layers.16",))


def test_prompt_only_activation_patch_and_cleanup():
    def net():
        return torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))

    donor, recipient = net(), net()
    with torch.no_grad():
        donor[0].weight.copy_(torch.eye(2) * 2)
        recipient[0].weight.copy_(torch.eye(2))
    x = torch.ones(1, 4, 2)
    with splice_messages(
        recipient, donor, ("0",), positions=torch.tensor([[True, True, False, False]])
    ) as (capture, replace):
        with capture():
            donor(x)
        with replace():
            torch.testing.assert_close(recipient(x)[0, :, 0], torch.tensor([2.0, 2.0, 1.0, 1.0]))
    torch.testing.assert_close(recipient(x), x)


def test_scientific_config_is_distinct_from_execution_and_storage():
    spec = ExperimentC.load(CONFIG)
    assert spec.runtime["gpu_class"] == "b200"
    assert (
        spec.model_copy(update={"training_preflight_authorized": True}).fingerprint()
        == spec.fingerprint()
    )
    error = spec.model_dump()
    error["runtime"]["gpu_class"] = "rtx_pro_6000"
    with pytest.raises(ValueError, match="runtime contract"):
        ExperimentC.model_validate(error)
    light = resource_projection(spec, used_bytes=0, exposures=100_007_936)
    conservative = resource_projection(
        spec,
        used_bytes=0,
        exposures=100_007_936,
        staging_slots=1,
        source_payloads_in_baseline=True,
        filesystem_free_bytes=2 * 10**12,
    )
    assert conservative["full_checkpoint_slots"] == 3
    assert conservative["source_download_reserve_bytes"] == 0
    assert (
        conservative["rolling_and_staging_checkpoint_bytes"]
        > light["rolling_and_staging_checkpoint_bytes"]
    )


def test_evidence_checks_real_hash_and_document_identity(tmp_path):
    import types

    path = tmp_path / "input.json"
    path.write_text('{"status":"FAIL"}')
    with pytest.raises(PermissionError, match="SHA-256 mismatch"):
        EvidenceRef(path=path, sha256="0" * 64).load()
    ref = {"path": str(path), "sha256": sha256(path)}
    assert EvidenceRef.model_validate(ref).load()["status"] == "FAIL"
    spec = ExperimentC.load(CONFIG)
    with pytest.raises(PermissionError, match="is missing"):
        validate_evidence(spec, "preflight", {}, steps=4, git_sha="a" * 40)
    refs = dict.fromkeys(
        ("source_verification", "dataset", "alignment", "storage", "c0", "c1"), ref
    )
    with pytest.raises(PermissionError, match="identity or outcome"):
        validate_evidence(spec, "preflight", refs, steps=4, git_sha="a" * 40)
    args = types.SimpleNamespace(
        strategy="model_owned",
        skip_checkpoint=False,
        experiment_c_authorization=None,
        experiment_c_evidence=None,
    )
    with pytest.raises(PermissionError, match="requires researcher authorization"):
        TrainingBridge(CONFIG, args, "a" * 40)


def test_related_document_cursor_resumes_on_exact_byte_boundary(tmp_path):
    file = tmp_path / "docs.jsonl"
    rows = [{"text": word, "source_uri": "fixture"} for word in ("Año", "ferry", "harbor")]
    file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    stream = ManifestDocuments(file, sha256(file))
    it = iter(stream)
    assert next(it)["text"] == "Año"
    state = stream.state_dict()
    assert next(it)["text"] == "ferry"
    restored = ManifestDocuments(file, sha256(file))
    restored.load_state_dict(state)
    assert [row["text"] for row in restored] == ["ferry", "harbor"]
    with pytest.raises(ValueError, match="JSONL boundary"):
        restored.load_state_dict({**state, "offset": state["offset"] + 1})


def test_recovery_resamples_identical_families_and_returns_ratio_interval():
    rows = [
        {
            "family": str(i),
            "native_a": 1.0,
            "native_b": 1.0 + value,
            "aspd_a": 0.5,
            "aspd_b": 0.5 + 0.7 * value,
        }
        for i, value in enumerate((0.2, 0.4, 0.5, 0.6))
    ]
    summary = recovery(rows, minimum_native=0.01)
    assert summary["recovery"] == pytest.approx(0.7)
    assert summary["recovery_family_bootstrap_95"] == pytest.approx([0.7, 0.7])


def test_two_domain_stream_rolls_back_pending_and_dedup_coordinates(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from aspd.multimodel.v3.data import HashSplitPolicy
    from aspd.multimodel.v3.experiment_c import ORDER
    from aspd.multimodel.v3.experiment_c_data import MixedAnchorStream
    from aspd.multimodel.v3.production_stream import PileAlignedAnchorStream

    backend = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "foo": 1, **{f"record{i}": i + 2 for i in range(60)}},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")

    def domain(start, name):
        path = tmp_path / f"{name}.jsonl"
        rows = [
            {"text": " ".join([f"record{i}"] + ["foo"] * 420), "source_uri": name}
            for i in range(start, start + 30)
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return PileAlignedAnchorStream(
            dataset=ManifestDocuments(path, sha256(path)),
            dataset_id=name,
            dataset_revision=sha256(path),
            tokenizers=dict.fromkeys(ORDER, fast),
            tokenizer_revisions=dict.fromkeys(ORDER, "synthetic"),
            split_policy=HashSplitPolicy(1000, frozenset(range(10)), frozenset(range(10, 20)), 0),
            dedup_path=tmp_path / f"{name}.sqlite",
            sequence_length=512,
            model_order=ORDER,
        )

    stream = MixedAnchorStream(domain(0, "general"), domain(30, "related"))
    try:
        seen = set(stream.next_pool().anchor_ids)
        cursor = stream.state_dict()
        future = [stream.next_pool() for _ in range(2)]
        assert stream.related.dedup.high_water > cursor["related"]["dedup_high_water"]
        assert cursor["general"]["pending"] and cursor["related"]["pending"]
        stream.load_state_dict(cursor)
        assert stream.general.dedup.high_water == cursor["general"]["dedup_high_water"]
        assert stream.related.dedup.high_water == cursor["related"]["dedup_high_water"]
        for base in future:
            restored = stream.next_pool()
            assert restored.to_payload() == base.to_payload()
            assert not seen.intersection(restored.anchor_ids)
            seen.update(restored.anchor_ids)
        assert len(seen) == 3 * 2048
        assert len(stream.recovery_databases()) == 2
    finally:
        stream.close()


@pytest.mark.parametrize(
    "mutate, match",
    [
        ("none", None),
        ("commit", "authorization identity"),
        ("config", "scientific configuration"),
        ("source", "schema, identity"),
        ("hash", "SHA-256 mismatch"),
        ("c0", "C0 behavioral criteria"),
        ("c1", "C1 window"),
        ("storage", "storage admission"),
        ("exposures", "stage ceiling"),
        ("stale", "storage admission"),
    ],
)
def test_synthetic_training_evidence_contract(tmp_path, monkeypatch, mutate, match):
    from datetime import UTC, datetime, timedelta

    from aspd.multimodel.v3.experiment_c import Source

    # Synthetic admission records only. Never call the optimizer entry point.
    cfg = ExperimentC.load(CONFIG)
    related = tmp_path / "related.json"
    payload = cfg.model_dump()
    payload["data"]["related_source_manifest"] = str(related)
    payload["selected_layers"] = tuple(range(7, 15))
    cfg = ExperimentC.model_validate(payload)
    monkeypatch.setattr(Source, "verify_payload", lambda *args: None)
    revisions = {source.key: source.revision for source in cfg.models}

    def record(kind, **body):
        path = tmp_path / f"{kind}.json"
        data = {
            "schema_version": 1,
            "kind": kind,
            "experiment": cfg.experiment_family,
            "status": "PASS",
            "source_revisions": revisions,
            **body,
        }
        path.write_text(json.dumps(data))
        return {"path": str(path), "sha256": sha256(path)}

    related_ref = record("related_sources", sources=["fixture"])
    related.write_bytes(Path(related_ref["path"]).read_bytes())
    layers = list(cfg.selected_layers)
    steps = 4
    evidence = {
        "source_verification": record(
            "source_verification",
            snapshots=str(tmp_path),
            weights={s.key: s.weight_sha256 for s in cfg.models},
            **({"source_revisions": {"reference": "0" * 40}} if mutate == "source" else {}),
        ),
        "dataset": record(
            "dataset",
            related_source_manifest=str(related),
            related_source_manifest_sha256=sha256(related),
            general_dataset_revision=cfg.data["dataset_revision"],
            aligned_train_anchors={"general": 50_000, "related": 5000},
            deduplication_verified=True,
            split_leakage_verified=True,
        ),
        "storage": record(
            "storage",
            measured_at=(
                datetime.now(UTC) - timedelta(days=8 if mutate == "stale" else 0)
            ).isoformat(),
            authorized_exposures=steps * 8192,
            project_ceiling_bytes=10**12,
            project_peak_estimate_bytes=10**12 + 1 if mutate == "storage" else 10**12 - 1,
            project_deficit_bytes=0,
            full_checkpoint_slots=3,
            one_full_checkpoint_estimate_bytes=10**11,
            project_storage_roots=cfg.runtime["project_storage_roots"],
            filesystem_remaining_after_peak_bytes=9 * 10**11,
        ),
        "c0": record(
            "c0",
            scope="independent_behavioral_qualification",
            qualified_rubric=True,
            paired_prompt_count=800,
            milsub_qer=0.55 if mutate == "c0" else 0.75,
            reference_qer=0.2,
            on_topic=0.98,
            independent_family_generalization=True,
            general_capability_pass=True,
        ),
        "c1": record(
            "c1",
            scope="independent_localization_confirmation",
            selected_layers=list(range(8)) if mutate == "c1" else layers,
            intervention="joint_native_weight_swap",
            window_coverage_qualified=True,
            controls={"identity": True, "sham": True, "donor_endpoint": True},
        ),
    }
    evidence["alignment"] = record(
        "alignment",
        dataset_sha256=evidence["dataset"]["sha256"],
        policy="exact_canonical_prefix_intersection",
        future_token_leakage=False,
        pending_document_resume_verified=True,
    )
    if mutate == "hash":
        evidence["alignment"]["sha256"] = "0" * 64
    authorization = {
        "experiment": cfg.experiment_family,
        "stage": "preflight",
        "git_sha": "c" * 40 if mutate == "commit" else "a" * 40,
        "scientific_configuration_sha256": cfg.fingerprint(),
        "selected_layers": layers,
        "runtime": {"gpu_class": "b200", "gpu_count": 2, "world_size": 2},
        "evidence": evidence,
        "authorized_exposures": steps * 8192,
    }

    def validate():
        return cfg.training_admission(
            "preflight",
            authorization,
            git_sha="a" * 40,
            config_sha="0" * 64 if mutate == "config" else cfg.fingerprint(),
            evidence=evidence,
            steps=21 if mutate == "exposures" else steps,
        )

    if match:
        with pytest.raises(PermissionError, match=match):
            validate()
    else:
        validate()
