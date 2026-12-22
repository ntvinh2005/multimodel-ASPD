"""Regression coverage for reviewer-reported production integration defects."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from aspd.multimodel.llama_four.data import CORPUS_SCHEMA, Corpus, build_store
from aspd.multimodel.llama_four.metrics import aggregate
from aspd.multimodel.llama_four.native import load_native, source_layouts
from aspd.multimodel.llama_four.settings import Settings
from aspd.multimodel.llama_four.storage import ProjectStorage, allocated_bytes, lustre_headroom
from aspd.multimodel.llama_four.trainer import gradient_diagnostic
from aspd.multimodel.llama_four.verification import window_probe
from aspd.multimodel.v3.llama_four import ORDER

CPU = torch.device("cpu")
CONFIG = "configs/llama_four_aspd/tiny_cpu.json"


def test_production_load_native_uses_exact_snapshot_for_every_real_peft_merge(
    tmp_path, monkeypatch
):
    settings = Settings.read(CONFIG)
    _, layouts = source_layouts(settings)
    paths = {name: tmp_path / name for name in ORDER}

    def fresh_base():
        return load_native(settings, layouts["base"], {}, CPU)[0]

    fresh_base().save_pretrained(paths["base"])
    for rank, name in enumerate(ORDER[1:], 1):
        adapter = get_peft_model(
            fresh_base(), LoraConfig(r=2, lora_alpha=4, use_rslora=True, target_modules=["q_proj"])
        )
        lora = adapter.get_base_model().model.layers[0].self_attn.q_proj
        with torch.no_grad():
            lora.lora_A.default.weight.fill_(0.125)
            lora.lora_B.default.weight.fill_(0.125 * rank)
        adapter.save_pretrained(paths[name])

    real_load = PeftModel.from_pretrained
    adapter_paths = []

    def record(model, path, **kwargs):
        adapter_paths.append(Path(path))
        return real_load(model, path, **kwargs)

    monkeypatch.setattr(PeftModel, "from_pretrained", record)
    real = replace(settings, synthetic=False)
    reference, ref_hold = load_native(real, layouts["base"], paths, CPU)
    assert not ref_hold
    original = reference.model.layers[0].self_attn.q_proj.weight.detach().clone()
    for rank, name in enumerate(ORDER[1:], 1):
        inspected = []

        def before_merge(wrapped, *, inspected=inspected):
            inspected.append(
                wrapped.get_base_model().model.layers[0].self_attn.q_proj.scaling["default"]
            )

        merged, held = load_native(real, layouts[name], paths, CPU, before_merge=before_merge)
        assert set(held) == {target.key.split(".", 1)[1] for target in layouts[name].targets()}
        assert torch.equal(held["L00.q"], original)
        assert inspected == [4 / 2**0.5]
        delta = 2 * 0.125**2 * rank * inspected[0]
        result = merged.model.layers[0].self_attn.q_proj.weight
        expected = original + torch.full_like(original, delta)
        assert torch.equal(result, expected)
        assert not any(parameter.requires_grad for parameter in merged.parameters())
        assert torch.equal(reference.model.layers[0].self_attn.q_proj.weight, original)
    assert adapter_paths == [paths[name] for name in ORDER[1:]]


def test_corpus_exclusion_matches_punctuation_and_rejects_old_manifests(tmp_path):
    raw, exclusions = tmp_path / "raw.jsonl", tmp_path / "exclusions.json"
    texts = [
        "What should I do?",
        "“What should I do?”",
        'A message said "WHAT should I do?" today.',
        "［What   should I do?］",
        "The manual describes rivers and hills.",
    ]
    raw.write_text(
        "".join(
            json.dumps(
                {
                    "text": text,
                    "source": "test",
                    "revision": "1",
                    "license": "CC0",
                    "domain": "general",
                }
            )
            + "\n"
            for text in texts
        )
    )
    exclusions.write_text(json.dumps(["What should I do?"]))
    config = Settings.read(CONFIG)
    data = tmp_path / "prepared.sqlite"
    manifest = build_store(raw, data, None, config, exclusions)
    info = json.loads(manifest.read_text())
    assert info["schema"] == CORPUS_SCHEMA
    assert info["exclusion_count"] == 1
    assert info["rejections"]["excluded_text"] == 4
    with Corpus(data, config).store as store:
        assert store.execute("SELECT COUNT(*) FROM docs").fetchone() == (1,)
    info["schema"] = CORPUS_SCHEMA - 1
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Dataset/schema"):
        Corpus(data, config)
    for invalid in ([], "", [" "], [5], {"prompt": "text"}):
        exclusions.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="nonempty JSON array"):
            build_store(
                raw, tmp_path / "new.sqlite", None, replace(config, synthetic=False), exclusions
            )
    assert not (tmp_path / "new.incomplete").exists()


def test_summary_uses_targets_and_energy_weighted_delta(tmp_path):
    health = {
        key: {
            "effective_size": 9,
            "top_10pct_share": 0.5,
            "fired_fraction": 0.7,
            "dead_fraction": 0.05,
        }
        for key in ("all", "shared", "delta")
    }
    for rank, name in enumerate(ORDER):
        pool = {
            "ordered_anchor_sha256": "one",
            "activation/pre/12": 1 + rank,
            "internal_fvu": 0.2,
            f"internal/{name}.L12.q": 2 + rank,
            "health/pre": health,
        }
        if rank:
            pool["delta/L12.q"] = {
                "error": 1.0,
                "native_energy": rank,
                "prediction_energy": rank,
                "dot": rank,
            }
            pool["delta/L12.k"] = {
                "error": 10.0,
                "native_energy": 9 * rank,
                "prediction_energy": 0.0,
                "dot": 0.0,
            }
        second = {**pool, "ordered_anchor_sha256": "two"}
        rows = [
            {
                "event": "update",
                "stage": "B",
                "update": 7,
                "exposures": 100,
                "pools": [pool, second],
            },
            {"event": "validation", "stage": "B", "update": 7, "pools": [pool, second]},
        ]
        if rank == 0:
            rows.append({**rows[0], "update": 8})
        (tmp_path / f"metrics-{rank}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    report = aggregate(tmp_path)
    assert len(report["training"]) == len(report["validation"]) == 1
    assert report["incomplete_events"][0]["missing_models"] == list(ORDER[1:])
    row = report["validation"][0]
    assert row["ordered_anchors_verified"]
    assert row["models"]["finance"]["activation_fvu_by_bank"] == {"pre": 3}
    assert row["models"]["finance"]["internal_fvu_by_matrix"] == {"L12.q": 4}
    assert row["models"]["finance"]["delta_reconstruction"][
        "relative_squared_error"
    ] == pytest.approx(11 / 20)
    assert row["models"]["finance"]["delta_reconstruction"]["cosine_similarity"] == pytest.approx(
        0.1**0.5
    )
    assert row["shared_gate_health_by_bank"]["pre"]["delta"] == health["delta"]
    path = tmp_path / "metrics-3.jsonl"
    path.write_text(path.read_text().replace('"one"', '"mismatch"'))
    with pytest.raises(ValueError, match="ordered anchor"):
        aggregate(tmp_path)


def test_project_ceiling_counts_other_runs_and_hardlinks(tmp_path,monkeypatch):
    current = tmp_path / "new" / "run"
    other = tmp_path / "older"
    current.mkdir(parents=True)
    other.mkdir()
    artifact = other / "payload"
    artifact.write_bytes(b"x" * 65536)
    link=current/"hardlink"
    try:
        link.hardlink_to(artifact)
    except OSError as exc:
        if getattr(exc,"winerror",None) not in (1,50):raise
        # exFAT lacks hardlinks. Model two directory entries with the same inode.
        link.touch()
        cls=type(link)
        original=cls.lstat
        monkeypatch.setattr(cls,"lstat",lambda p:original(artifact if p==link else p))
    used = allocated_bytes((tmp_path, other))
    assert used == allocated_bytes((tmp_path,))
    local = allocated_bytes((current,))
    assert used > local
    policy = ProjectStorage((tmp_path,), current, ceiling=used + 10, reserve=0, synthetic=True)
    assert policy.check(10)["project_allocated_bytes"] == used
    with pytest.raises(OSError, match="Storage admission denied"):
        policy.check(11)
    with pytest.raises(ValueError, match="outside"):
        ProjectStorage((other,), current, ceiling=used, reserve=0, synthetic=True)


def test_lustre_headroom_binds_project_and_uses_tighter_quota(monkeypatch, tmp_path):
    def command(args, **_kwargs):
        if args[1] == "project":
            return "685 P /path\n"
        return "Disk quotas\n/path 200 250 400 0 2 0 0\n"

    monkeypatch.setattr("aspd.multimodel.llama_four.storage.subprocess.check_output", command)
    assert lustre_headroom(tmp_path, 685) == 51200
    with pytest.raises(ValueError, match="not assigned"):
        lustre_headroom(tmp_path, 900)


def test_bidirectional_swap_changes_both_margins_and_restores_models():
    settings = Settings.read(CONFIG)
    _, layouts = source_layouts(settings)
    base, _ = load_native(settings, layouts["base"], {}, CPU)
    target, _ = load_native(settings, layouts["medical"], {}, CPU)
    originals = [
        {name: value.clone() for name, value in model.state_dict().items()}
        for model in (base, target)
    ]

    def tokenizer(text, **_options):
        return SimpleNamespace(input_ids=[1, *(3 + ord(value) % 38 for value in text)])

    example = {"prompt": "sky", "preferred": " blue", "foil": " tan"}
    result = window_probe(base, target, tokenizer, [example], CPU, controls=[example])
    for cohort in result["cohorts"].values():
        native_a, native_b = cohort["reference"], cohort["donor"]
        full_window = cohort["windows"]["0"]
        assert native_a != native_b
        assert full_window["target_to_reference"]["margins"] == native_b
        assert full_window["reference_to_target"]["margins"] == native_a
        restore = full_window["target_to_reference"]["mean_change"]
        suppress = full_window["reference_to_target"]["mean_change"]
        assert restore == [-value for value in suppress]
    for model, initial in zip((base, target), originals, strict=True):
        assert all(torch.equal(value, initial[name]) for name, value in model.state_dict().items())


def test_gradient_diagnostic_reports_ratio_and_sign_without_recalibration():
    diagnostic = gradient_diagnostic(torch.tensor([4.0, 9.0, -6.0]), 0.25)
    assert diagnostic["raw_delta_to_internal_ratio"] == 1.5
    assert diagnostic["weighted_delta_to_internal_ratio"] == 0.375
    assert diagnostic["cosine"] == -1.0
    assert gradient_diagnostic(torch.tensor([4.0, 0.0, 0.0]), 0.0)["cosine"] is None
