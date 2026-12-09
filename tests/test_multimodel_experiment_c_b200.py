from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from aspd.multimodel.cli.evaluate_experiment_c_pilot import select_evaluation_checkpoint
from aspd.multimodel.cli.experiment_c_inference import IndependentTopK, prompt_seed
from aspd.multimodel.cli.experiment_c_localization import select_weights, weight_groups
from aspd.multimodel.cli.experiment_c_prepare_500 import verify_checkpoint
from aspd.multimodel.v3.experiment_c import ExperimentC, resource_projection, sha256
from aspd.multimodel.v3.experiment_c_admission import (
    EARLY_AUXK_PROBE_DEAD_FEATURES,
    EvidenceRef,
    validate_auxk_runtime_canary,
    validate_evidence,
)
from aspd.multimodel.v3.experiment_c_native import recovery, splice_messages
from aspd.multimodel.v3.experiment_c_population import behavioral_population, contrastive_population
from aspd.multimodel.v3.experiment_c_training import ManifestDocuments, TrainingBridge

CONFIG = (
    Path(__file__).resolve().parents[1] / "configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml"
)


def test_health_checkpoint_can_be_inspected_without_qualifying_training(tmp_path):
    step = 833
    exposures = step * 8192
    checkpoint = tmp_path / f"step-{step:09d}"
    checkpoint.mkdir()
    manifest = checkpoint / "manifest.json"
    manifest.write_text(json.dumps({"status": "COMPLETE", "step": step}))
    digest = sha256(manifest)
    (checkpoint / "COMPLETE").write_text(json.dumps({"manifest_sha256": digest}))
    paused = {
        "status": "PAUSED_HEALTH_REVIEW",
        "checkpoint_path": str(checkpoint),
        "optimizer_steps": step,
        "accepted_exposures": exposures,
        "experiment_c_final_accounting": {
            "accepted_exposures": exposures, "unique_anchors": exposures, "repeated_exposures": 0
        },
        "pending_review": {"reasons": ["HEALTH"], "accepted_exposures": exposures},
        "recovery_checkpoint": {"manifest_sha256": digest},
    }
    assert select_evaluation_checkpoint(paused, health_pause=True) == (checkpoint, step)
    with pytest.raises(PermissionError, match="does not match"):
        verify_checkpoint(paused, step)
    with pytest.raises(PermissionError, match="health review receipt"):
        select_evaluation_checkpoint(
            {**paused, "recovery_checkpoint": {"manifest_sha256": "0" * 64}}, health_pause=True
        )


@pytest.mark.parametrize("fault", [None, "wrong_checkpoint", "gradient", "memory", "omitted"])
@pytest.mark.parametrize("early_step", [None, 4])
def test_auxk_runtime_requires_real_pool_evidence(tmp_path, fault, early_step):
    gradient = {"activation_banks.pre.layer": 1e-7, "local_encoders.mid.weight": 1e-4}
    if fault != "omitted":
        gradient["shared_encoders.mid.weight"] = 0.1 if fault == "gradient" else 1e-4
    rows = [
        {
            "model": model,
            "passes": True,
            "dead_features": dict.fromkeys(("pre", "mid"), EARLY_AUXK_PROBE_DEAD_FEATURES),
            "backends": {
                "indexed": {"losses": {"auxk": 0.5}, "peak_allocated_bytes_without_adam": 100},
                "dense_fp32": {"peak_allocated_bytes_without_adam": 110 if fault == "memory" else 50},
            },
            "loss_relative_errors": dict.fromkeys(("activation", "auxk", "internal", "total"), 1e-7),
            "parameter_gradient_relative_errors": gradient,
        }
        for model in ("reference", "milsub")
    ]
    checkpoint_sha, corpus_sha = "a" * 64, "b" * 64
    path = tmp_path / "parity.json"
    path.write_text(json.dumps({
        "status": "PASS",
        "scope": "native_pool_auxk_fp32_parity_without_adam" if early_step is None
        else "preflight_native_pool_auxk_fp32_parity_with_probe_dead_mask",
        "split": "validation",
        "optimizer_steps": early_step or 500,
        "unique_validation_anchors": 2048,
        "checkpoint_manifest_sha256": ("c" * 64 if fault == "wrong_checkpoint" else checkpoint_sha),
        "dataset_manifest_sha256": corpus_sha,
        "pools": [{"models": rows}],
    }))
    ref = EvidenceRef(path=path, sha256=sha256(path))
    args = (
        ref,
        {"checkpoint_manifest": {"sha256": checkpoint_sha}},
        {"dataset_manifest_sha256": corpus_sha},
    )
    if fault is None:
        validate_auxk_runtime_canary(*args, initial=True, early_step=early_step)
        if early_step:
            with pytest.raises(PermissionError, match="stale or incompatible"):
                validate_auxk_runtime_canary(*args, initial=True)
            return
        with pytest.raises(PermissionError, match="stale or incompatible"):
            validate_auxk_runtime_canary(*args, initial=False)
        args[2]["experiment_c_auxk_canary_sha256"] = ref.sha256
        validate_auxk_runtime_canary(*args, initial=False)
    else:
        with pytest.raises(PermissionError, match="AuxK"):
            validate_auxk_runtime_canary(*args, initial=True, early_step=early_step)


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
    assert conservative["full_checkpoint_slots"] == 2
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


def test_extended_corpus_restores_existing_byte_cursor_and_rejects_replacement(tmp_path):
    def payload(text):
        return (
            json.dumps({"text": text, "source_uri": "fixture"}, ensure_ascii=False) + "\n"
        ).encode()

    old = tmp_path / "original.jsonl"
    old.write_bytes(payload("Año") + payload("ferry"))
    prefix = EvidenceRef(path=old, sha256=sha256(old))
    current = ManifestDocuments.from_evidence(prefix)
    iterator = iter(current)
    assert next(iterator)["text"] == "Año"
    cursor = current.state_dict()
    iterator.close()

    new = tmp_path / "expanded.jsonl"
    new.write_bytes(old.read_bytes() + payload("harbor"))
    expanded = ManifestDocuments.from_evidence(EvidenceRef(path=new, sha256=sha256(new)), prefix)
    expanded.load_state_dict(cursor)
    assert [row["text"] for row in expanded] == ["ferry", "harbor"]

    new.write_bytes(new.read_bytes().replace(b"ferry", b"boats"))
    with pytest.raises(PermissionError, match="preserve the verified prefix"):
        ManifestDocuments.from_evidence(EvidenceRef(path=new, sha256=sha256(new)), prefix)


def test_pilot_validation_stream_cannot_consume_train_or_test_documents(tmp_path):
    import hashlib

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument
    from aspd.multimodel.v3.experiment_c import ORDER
    from aspd.multimodel.v3.production_stream import PileAlignedAnchorStream

    backend = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "foo": 1, **{f"doc{i}": i + 2 for i in range(40)}}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    split = HashSplitPolicy(10, frozenset({0, 1}), frozenset({2, 3}), 0)
    rows = [
        {"text": " ".join([f"doc{i}"] + ["foo"] * 30), "source_uri": "fixture"} for i in range(40)
    ]
    baseline = {
        key: split.split(SourceDocument(key, "fixture", row["text"], key))
        for row in rows
        for key in [hashlib.sha256(row["text"].encode()).hexdigest()]
    }
    assert set(baseline.values()) == {"train", "validation", "test"}
    path = tmp_path / "fixture.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stream = PileAlignedAnchorStream(
        dataset=ManifestDocuments(path, sha256(path)),
        dataset_id="fixture",
        dataset_revision="pinned",
        tokenizers=dict.fromkeys(ORDER, tokenizer),
        tokenizer_revisions=dict.fromkeys(ORDER, "fixture"),
        split_policy=split,
        dedup_path=tmp_path / "validation.sqlite",
        model_order=ORDER,
        target_split="validation",
    )
    try:
        pool = stream.next_pool(pool_anchors=42)
        assert pool.document_ids
        assert {baseline[key] for key in pool.document_ids} == {"validation"}
        assert stream.provenance["target_split"] == "validation"
    finally:
        stream.close()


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
        ("c0", "original C0 and QER statuses"),
        ("c1", "C1 window"),
        ("storage", "storage admission"),
        ("exposures", "stage ceiling"),
        ("stale", "storage admission"),
        ("bounded", None),
        ("bounded_unbound", "stage-bound authorization"),
        ("bounded_bad_parent", "not an ancestor"),
        ("bounded_wrong_digest", "preflight.json"),
        ("extension", None),
        ("extension_unbound", "extension resume requires stage-bound authorization"),
        ("extension_without_replay", "extension changed the admitted prefix or alignment"),
        ("extension_wrong_alignment", "predecessor training evidence"),
        ("extension_storage_override", None),
        ("extension_storage_unapproved", "storage admission"),
        ("extension_storage_wrong_ceiling", "storage admission"),
    ],
)
def test_synthetic_training_evidence_contract(tmp_path, monkeypatch, mutate, match):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from aspd.multimodel.cli import experiment_c_confirm
    from aspd.multimodel.v3 import experiment_c_admission, experiment_c_behavior_gate
    from aspd.multimodel.v3.experiment_c import Source

    # This test isolates authorization and storage branches from measurement fixtures.
    def verify_c0(record, _revisions):
        if record["original_c0_qualification"] != "UNQUALIFIED":
            raise PermissionError("original C0 and QER statuses changed")

    def verify_c1(record, layers):
        if record["selected_layers"] != list(layers):
            raise PermissionError("C1 window mismatch")

    monkeypatch.setattr(experiment_c_behavior_gate, "validate_gate", verify_c0)
    monkeypatch.setattr(experiment_c_confirm, "validate_measurement", verify_c1)
    # Synthetic admission records only. Never call the optimizer entry point.
    cfg = ExperimentC.load(CONFIG)
    related = tmp_path / "related.json"
    payload = cfg.model_dump()
    payload["data"]["related_source_manifest"] = str(related)
    payload["selected_layers"] = tuple(range(7, 15))
    cfg = ExperimentC.model_validate(payload)
    monkeypatch.setattr(Source, "verify_payload", lambda *args: None)
    revisions = {source.key: source.revision for source in cfg.models}

    def record(kind, *, filename=None, **body):
        path = tmp_path / f"{filename or kind}.json"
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
    bounded = mutate.startswith("bounded")
    extending = mutate.startswith("extension")
    storage_exception = mutate.startswith("extension_storage")
    stage = "production" if extending else "pilot" if bounded else "preflight"
    steps = 30518 if extending else 1221 if bounded else 4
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
            aligned_train_anchors={"general": 90_007_143, "related": 10_000_793},
            general_stream={"synthetic": True},
            related_stream={"synthetic": True},
            deduplication_verified=True,
            split_leakage_verified=True,
        ),
        "storage": record(
            "storage",
            measured_at=(
                datetime.now(UTC) - timedelta(days=8 if mutate == "stale" else 0)
            ).isoformat(),
            authorized_exposures=steps * 8192,
            project_ceiling_bytes=1_200_000_000_000 if storage_exception else 10**12,
            project_peak_estimate_bytes=(
                1_165_000_000_000
                if storage_exception
                else 10**12 + 1
                if mutate == "storage"
                else 10**12 - 1
            ),
            project_deficit_bytes=0,
            full_checkpoint_slots=2,
            one_full_checkpoint_estimate_bytes=10**11,
            project_storage_roots=cfg.runtime["project_storage_roots"],
            filesystem_remaining_after_peak_bytes=9 * 10**11,
        ),
        "c0": record(
            "c0",
            scope="independent_behavioral_qualification",
            qualified_rubric=True,
            paired_prompt_count=800,
            milsub_qer=0.75,
            original_c0_qualification="PASS" if mutate == "c0" else "UNQUALIFIED",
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
        tokenizer_sha256={key: "f" * 64 for key in revisions},
    )
    if mutate == "hash":
        evidence["alignment"]["sha256"] = "0" * 64
    if bounded or extending:
        old_dataset = evidence["dataset"]
        old_alignment = evidence["alignment"]
        checkpoint_step = 500 if bounded else 12208
        base = {
            "git_sha": "b" * 40,
            "strategy": "model_owned",
            "world_size": 2,
            "config_fingerprint": cfg.fingerprint(),
            "dataset_manifest_sha256": evidence["dataset"]["sha256"],
            "alignment_manifest_sha256": (
                "x" * 64 if mutate == "extension_wrong_alignment" else old_alignment["sha256"]
            ),
            "runtime_fingerprint": "r" * 64,
            "model_revisions": revisions,
        }
        proof = {}
        if bounded:
            preflight = record(
                "preflight",
                **base,
                mode="preflight",
                optimizer_steps=4,
                checkpoint_path=str(tmp_path / "preflight_checkpoint"),
                uninterrupted_vs_resumed_next_update="BITWISE_EXACT",
                checkpoint_parameter_and_adam_restore_probe="PASS",
                dcp_save_reload_resume_update="PASS",
            )
            proof["original_preflight"] = (
                {**preflight, "sha256": "f" * 64} if mutate == "bounded_wrong_digest" else preflight
            )
        checkpoint = record(
            "checkpoint",
            status="COMPLETE",
            world_size=2,
            config_fingerprint=cfg.fingerprint(),
            step=checkpoint_step,
            dataset_manifest_sha256=old_dataset["sha256"],
        )
        (tmp_path / "COMPLETE").write_text(json.dumps({"manifest_sha256": checkpoint["sha256"]}))
        evidence["predecessor"] = record(
            "predecessor",
            stage="bounded_pilot" if bounded else "production",
            reviewed_git_sha="a" * 40,
            completed_steps=checkpoint_step,
            scientific_configuration_sha256=cfg.fingerprint(),
            checkpoint_manifest=checkpoint,
            stage_report=record(
                "report",
                **base,
                mode="pilot" if bounded else "main",
                optimizer_steps=checkpoint_step,
                accepted_exposures=checkpoint_step * 8192,
                experiment_c_final_accounting={
                    "repeated_exposures": 0,
                    "unique_anchors": checkpoint_step * 8192,
                },
                checkpoint_path=str(tmp_path),
                external_resume_checkpoint=str(tmp_path / "preflight_checkpoint"),
                source_state_immutability_by_rank=[
                    {
                        "model": key,
                        "status": "PASS",
                        "initial_sha256": "same",
                        "final_sha256": "same",
                    }
                    for key in revisions
                ],
            ),
            **proof,
        )
        monkeypatch.setattr(
            experiment_c_admission.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(
                returncode=1 if mutate == "bounded_bad_parent" else 0
            ),
        )
        if extending:
            old_dataset_fields = json.loads(Path(old_dataset["path"]).read_text())
            old_alignment_fields = json.loads(Path(old_alignment["path"]).read_text())
            for fields in (old_dataset_fields, old_alignment_fields):
                del fields["kind"]
            old_dataset_fields.update(
                aligned_train_anchors={"general": 450_006_221, "related": 50_000_691},
                corpus_extension={"prior_dataset": old_dataset, "prior_alignment": old_alignment},
            )
            evidence["dataset"] = record(
                "dataset", filename="expanded-dataset", **old_dataset_fields
            )
            old_alignment_fields.update(
                dataset_sha256=evidence["dataset"]["sha256"],
                extension_prefix_replay_verified=mutate != "extension_without_replay",
            )
            evidence["alignment"] = record(
                "alignment", filename="expanded-alignment", **old_alignment_fields
            )
    authorization = {
        "experiment": cfg.experiment_family,
        "stage": stage,
        "git_sha": "c" * 40 if mutate == "commit" else "a" * 40,
        "scientific_configuration_sha256": cfg.fingerprint(),
        "selected_layers": layers,
        "runtime": {"gpu_class": "b200", "gpu_count": 2, "world_size": 2},
        "evidence": evidence,
        "authorized_exposures": steps * 8192,
    }
    if mutate == "extension_storage_override":
        authorization["project_storage_ceiling_bytes"] = 1_200_000_000_000
    elif mutate == "extension_storage_wrong_ceiling":
        authorization["project_storage_ceiling_bytes"] = 1_190_000_000_000
    if mutate in {"bounded_unbound", "extension_unbound"}:
        del authorization["stage"], authorization["evidence"], authorization["authorized_exposures"]
        authorization.update(
            schema_version="conditional_v1",
            static_evidence={
                name: evidence[name]
                for name in ("source_verification", "dataset", "alignment", "c0", "c1")
            },
            maximum_optimizer_steps=61036,
            preflight_optimizer_steps=4,
            maximum_execution_hours=120,
        )

    def validate():
        return cfg.training_admission(
            stage,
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


def test_corpus_worker_rejects_empty_source_document_without_tokenizing():
    from aspd.multimodel.cli.experiment_c_capacity import inspect_document

    row = {"text": "", "source_group": "Wikipedia (en)", "domain": "general"}
    _, related, count, shingles = inspect_document(row)
    assert (related, count, shingles) == (False, 0, set())


def test_corpus_extension_preserves_prefix_bytes_and_cross_domain_dedup(tmp_path):
    import hashlib
    from collections import Counter
    from io import BytesIO

    from aspd.multimodel.cli.experiment_c_capacity import (
        DuplicateScreen,
        extension_input,
        seed_base_streams,
    )
    from aspd.multimodel.v3.data import HashSplitPolicy, SourceDocument

    split = HashSplitPolicy(1000, frozenset(range(10)), frozenset(range(10, 20)), 0)
    base = {"candidate_document_streams": {}, "accepted_train_anchors": {}}
    old_bytes = {}
    rows = {}
    for domain, text in (("general", "Vie quotidienne"), ("related", "Un phare côtier")):
        content = hashlib.sha256(text.encode()).hexdigest()
        partition = split.split(SourceDocument(content, domain, text, domain))
        row = {
            "id": domain,
            "domain": domain,
            "source_group": domain,
            "text": text,
            "split": partition,
            "content_sha256": content,
            "accepted_anchors": 4,
        }
        path = tmp_path / f"{domain}.jsonl"
        payload = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        path.write_bytes(payload)
        base["candidate_document_streams"][domain] = {
            "path": str(path),
            "bytes": len(payload),
            "sha256": sha256(path),
        }
        base["accepted_train_anchors"][domain] = 4 if partition == "train" else 0
        old_bytes[domain] = payload
        rows[domain] = row

    def evaluate(_function, items):
        return (
            (
                row["content_sha256"],
                row["domain"] == "related",
                row["accepted_anchors"],
                {row["domain"].encode()},
            )
            for row in items
        )

    outputs = {domain: BytesIO() for domain in rows}
    screen = DuplicateScreen()
    corpus = Counter()
    seed_base_streams(
        base,
        streams=outputs,
        screen=screen,
        split=split,
        anchors=Counter(),
        corpus=corpus,
        groups=Counter(),
        evaluate=evaluate,
    )
    assert {domain: output.getvalue() for domain, output in outputs.items()} == old_bytes
    new = {"text": "Independent document"}
    copied_to_other_domain = {**rows["general"], "domain": "related"}
    assert list(extension_input([copied_to_other_domain, new], screen.exact, corpus)) == [new]
    assert corpus["existing_prefix_documents_skipped"] == 1


def test_bounded_completion_requires_exact_exposures_and_sealed_checkpoint(tmp_path):
    from aspd.multimodel.cli.experiment_c_prepare_500 import verify_checkpoint
    from aspd.multimodel.v3.experiment_c import sha256

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"status": "COMPLETE", "step": 500}))
    (tmp_path / "COMPLETE").write_text(json.dumps({"manifest_sha256": sha256(manifest)}))
    report = {
        "checkpoint_path": str(tmp_path),
        "status": "PASS",
        "optimizer_steps": 500,
        "accepted_exposures": 4_096_000,
        "experiment_c_final_accounting": {
            "accepted_exposures": 4_096_000,
            "unique_anchors": 4_096_000,
            "repeated_exposures": 0,
        },
    }
    assert verify_checkpoint(report, 500) == tmp_path
    with pytest.raises(PermissionError, match="expected step"):
        verify_checkpoint(report, 499)
    manifest.write_text(json.dumps({"status": "COMPLETE", "step": 500, "changed": True}))
    with pytest.raises(PermissionError, match="expected step"):
        verify_checkpoint(report, 500)


def test_experiment_c_storage_credits_only_the_measured_existing_checkpoint(tmp_path):
    from aspd.multimodel.v3.experiment_c_admission import existing_recovery_checkpoint_bytes

    spec = ExperimentC.load(CONFIG)
    output = tmp_path / "training"
    checkpoint = output / "job_1" / "checkpoints" / "step-000000004"
    checkpoint.mkdir(parents=True)
    payload = checkpoint / "rank0.distcp"
    payload.write_bytes(b"state" * 1024)
    local = spec.model_copy(
        update={
            "runtime": {
                **spec.runtime,
                "project_storage_roots": [str(tmp_path)],
                "output_root": str(output),
            }
        }
    )
    occupied = existing_recovery_checkpoint_bytes(local, checkpoint)
    assert occupied >= 512
    full = resource_projection(
        local,
        used_bytes=10**11,
        exposures=4_096_000,
        source_payloads_in_baseline=True,
        staging_slots=1,
    )
    continuation = resource_projection(
        local,
        used_bytes=10**11,
        exposures=4_096_000,
        source_payloads_in_baseline=True,
        staging_slots=1,
        existing_recovery_checkpoint_bytes=occupied,
    )
    assert continuation["full_checkpoint_slots"] == full["full_checkpoint_slots"] == 2
    assert (
        continuation["project_peak_estimate_bytes"]
        == full["project_peak_estimate_bytes"] - occupied
    )
    (tmp_path / "other-reference").hardlink_to(payload)
    with pytest.raises(PermissionError, match="dedicated local files"):
        existing_recovery_checkpoint_bytes(local, checkpoint)


def test_numeric_confirmation_checks_and_exact_jaccard():
    from aspd.multimodel.cli.experiment_c_capacity import DuplicateScreen
    from aspd.multimodel.cli.experiment_c_confirm import qualification, summarize

    rows = [{"family": f"f{i // 5}", "prompt_id": f"p{i}"} for i in range(80)]
    none = [{"token_normalized": 0.0} for _ in rows]
    donor = [{"token_normalized": 0.25} for _ in rows]

    def intervention(value):
        return [{"token_normalized": value} for _ in rows]

    arm = {
        "native": none,
        "donor_native": donor,
        "identity": none,
        "sham_final_norm": none,
        "complete_donor": donor,
        "joint_native_weight_swaps": {
            "projection_only": intervention(0.2),
            "normalization_only": intervention(0.01),
            "full_layer": intervention(0.21),
        },
    }
    summary = summarize(rows, arm, 1, "token_normalized")
    assert all(qualification(summary, summary).values())
    arm["joint_native_weight_swaps"]["projection_only"] = intervention(0.15)
    failed = summarize(rows, arm, 1, "token_normalized")
    assert not qualification(failed, failed)["projection_only"]
    checker = DuplicateScreen()
    a = {i.to_bytes(2, "big") for i in range(20)}
    b = {i.to_bytes(2, "big") for i in range(1, 21)}
    c = {i.to_bytes(2, "big") for i in range(40, 60)}
    assert checker.collision("a", a) is None
    assert checker.collision("a", a) == "exact_duplicate"
    assert checker.collision("b", b) == "near_duplicate"
    assert checker.collision("c", c) is None


def test_verified_rolling_retains_rollback_on_interruption(tmp_path, monkeypatch):
    from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint, dist

    monkeypatch.setattr(ModelOwnedCheckpoint, "_rank_world", staticmethod(lambda: (0, 1)))
    monkeypatch.setattr(dist, "barrier", lambda: None)
    manager = ModelOwnedCheckpoint(tmp_path, keep_complete=1, verified_rolling=True)

    def make(step):
        directory = tmp_path / f"step-{step:09d}"
        rank = directory / "rank-00000"
        rank.joinpath("dcp").mkdir(parents=True)
        rank.joinpath("dcp", ".metadata").write_text("metadata")
        payload = rank / "dcp" / "__0_0.distcp"
        payload.write_text(f"payload step {step}")
        rank.joinpath("payload_sha256.json").write_text(json.dumps({payload.name: sha256(payload)}))
        rank.joinpath("sidecar.json").write_text("sidecar")
        recovery = directory / "recovery"
        recovery.mkdir()
        for suffix in (
            "exposure_ledger.sqlite",
            "stream_dedup.sqlite",
            "stream_dedup_related.sqlite",
        ):
            (recovery / suffix).write_text(suffix)
        manifest = {
            "status": "COMPLETE",
            "world_size": 1,
            "step": step,
            "config_fingerprint": "cfg",
            "config_file_sha256": "cfg",
            "dataset_manifest_sha256": "data",
            "rank_payload_manifest_sha256": {rank.name: sha256(rank / "payload_sha256.json")},
            "rank_sidecar_sha256": {rank.name: sha256(rank / "sidecar.json")},
            "rank_dcp_metadata_sha256": {rank.name: sha256(rank / "dcp" / ".metadata")},
            "recovery_database_sha256": {file.name: sha256(file) for file in recovery.iterdir()},
        }
        file = directory / "manifest.json"
        file.write_text(json.dumps(manifest))
        (directory / "COMPLETE").write_text(json.dumps({"manifest_sha256": sha256(file)}))
        return directory, payload

    old, _ = make(1)
    partial = tmp_path / ".step-000000002.incomplete"
    partial.mkdir()
    assert manager.complete_checkpoints() == [old]
    new, data = make(2)
    original = data.read_text()
    data.write_text("corrupted")
    with pytest.raises(ValueError, match="payload is missing or corrupt"):
        manager.verify_and_rotate(new)
    assert old.is_dir()
    data.write_text(original)
    assert manager.verify_and_rotate(new) == [old]
    assert new.is_dir() and not old.exists()


def test_500_step_scope_is_cumulative_and_rejects_other_ceiling(monkeypatch):
    from aspd.multimodel.v3 import experiment_c_admission

    spec = ExperimentC.load(CONFIG)
    payload = spec.model_dump()
    payload["data"]["related_source_manifest"] = "/experiment-c/verified-related.json"
    cfg = ExperimentC.model_validate(payload)
    evidence = {
        key: {"path": f"/experiment-c/{key}.json", "sha256": "1" * 64}
        for key in ("source_verification", "dataset", "alignment", "c0", "c1")
    }
    git_commit = "a" * 40
    authorization = {
        "schema_version": "conditional_v1",
        "experiment": cfg.experiment_family,
        "git_sha": git_commit,
        "scientific_configuration_sha256": cfg.fingerprint(),
        "selected_layers": list(cfg.selected_layers),
        "runtime": {"gpu_class": "b200", "gpu_count": 2, "world_size": 2},
        "static_evidence": evidence,
        "maximum_optimizer_steps": 500,
        "preflight_optimizer_steps": 4,
        "maximum_execution_hours": 120,
    }
    observed = []

    def check(_config, stage, _evidence, *, steps, git_sha):
        observed.append((stage, steps, git_sha))

    monkeypatch.setattr(experiment_c_admission, "validate_evidence", check)
    for stage, steps in (("preflight", 4), ("pilot", 500)):
        cfg.training_admission(
            stage,
            authorization,
            git_sha=git_commit,
            config_sha=cfg.fingerprint(),
            evidence=evidence,
            steps=steps,
        )
    for stage, steps in (
        ("preflight", 500),
        ("pilot", 501),
        ("pilot", 1221),
        ("production", 3052),
        ("preflight", 5),
    ):
        with pytest.raises(PermissionError, match="ceiling"):
            cfg.training_admission(
                stage,
                authorization,
                git_sha=git_commit,
                config_sha=cfg.fingerprint(),
                evidence=evidence,
                steps=steps,
            )
    assert observed == [("preflight", 4, git_commit), ("pilot", 500, git_commit)]
