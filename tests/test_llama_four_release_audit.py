"""Release regressions for observational metrics, lineage, storage and provenance."""

import json
from types import SimpleNamespace

import pytest
import torch

from aspd.multimodel.llama_four.data import Corpus, build_store
from aspd.multimodel.llama_four.firing import aggregate_firings, firing_record
from aspd.multimodel.llama_four.journal import EventJournal, create_attempt, recover_tail
from aspd.multimodel.llama_four.metrics import aggregate
from aspd.multimodel.llama_four.resources import resource_estimate
from aspd.multimodel.llama_four.settings import Settings
from aspd.multimodel.llama_four.storage import ProjectStorage, combined_preflight_plan
from aspd.multimodel.llama_four.trainer import firing_health
from aspd.multimodel.v3.llama_four import ORDER

CONFIG = "configs/llama_four_aspd/tiny_cpu.json"


def record(counts, anchors=4, shared=None, slots=None, dead=(0, 0)):
    shared = shared or len(counts) // 2
    slots = slots or [sum(counts[:shared]), sum(counts[shared:])]
    return firing_record(counts, anchors=anchors, shared_capacity=shared, slots=slots, dead=dead)


def test_disjoint_and_repeated_pool_supports():
    pools = [record([int(i // 1000 == j) for i in range(4000)]) for j in range(4)]
    disjoint = aggregate_firings(pools)
    repeated = aggregate_firings([pools[0]] * 4)
    assert disjoint["all"]["mean_per_pool_effective_dictionary_size"] == pytest.approx(1000)
    assert disjoint["all"]["global"]["effective_dictionary_size"] == pytest.approx(4000)
    assert repeated["all"]["global"]["effective_dictionary_size"] == pytest.approx(1000)
    assert disjoint["delta"]["global"]["fired_fraction"] == 1
    assert repeated["delta"]["global"]["fired_fraction"] == 0


def test_unequal_concentrated_and_empty_support():
    first = record([4, 0, 0, 0], slots=[4, 4], dead=(1, 2))
    second = record([1, 0, 1, 0], anchors=1, slots=[1, 1], dead=(0, 1))
    stats = aggregate_firings([first, second])
    assert stats["anchors"] == 5 and stats["pools"] == 2
    assert stats["all"]["mean_per_pool_effective_dictionary_size"] == pytest.approx(1.5)
    assert stats["all"]["global"]["effective_dictionary_size"] == pytest.approx(
        1 / ((5 / 6) ** (5 / 6) * (1 / 6) ** (1 / 6))
    )
    assert stats["all"]["global"]["top_10pct_share"] == pytest.approx(5 / 6)
    assert stats["all"]["positive_support"] == 6
    assert stats["all"]["selected_slots"] == 10
    assert stats["all"]["mean_active_components_per_anchor"] == 1.2
    assert stats["delta"]["training_dead_feature_fraction_at_last_pool"] == 0.5
    selected = torch.zeros(1, 4, 4, dtype=torch.bool)
    dead = torch.tensor([False, False, True, True])
    before = dead.clone()
    out = aggregate_firings([firing_health(selected, dead, 2, (1, 1))])
    assert torch.equal(dead, before)
    assert not selected.any()
    assert out["all"]["global"]["effective_dictionary_size"] == 0
    assert out["delta"]["training_dead_feature_fraction_at_last_pool"] == 1
    assert out["delta"]["positive_slot_utilization"] == 0


def make_attempt(root, command="train", prior=None, update=0, serial=0, stage="B"):
    source = (
        None
        if prior is None
        else {
            "run_id": prior["run_id"],
            "attempt_id": prior["attempt_id"],
            "update": update,
            "stage": stage,
            "serial": serial,
            "manifest_sha256": "a" * 64,
        }
    )
    return create_attempt(root, "run", command, source)


def append_event(root, attempt, update, *, value=0, event="update", ranks=range(4)):
    for rank in ranks:
        pre = record([2, 0, 0, 0], slots=(4, 4))
        mid = record([0, 0, 1, 1], slots=(4, 4))
        pool = {"ordered_anchor_sha256": f"p{update}", "anchor_count": 4, "activation_fvu": value}
        if rank == 0:
            pool.update({"firing/pre": pre, "firing/mid": mid})
        EventJournal(root, rank, attempt).emit(
            {
                "event": event,
                "update": update,
                "stage": "B",
                "stage_update": update,
                "exposures": 4 * update,
                "pools": [pool],
            }
        )


def test_rollback_repeated_resume_and_checkpoint_evaluation(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"run_id": "run"}))
    first = make_attempt(tmp_path)
    for update in (1, 2, 3):
        append_event(tmp_path, first, update, value=update)
    append_event(tmp_path, first, 3, event="validation")
    resumed = make_attempt(tmp_path, prior=first, serial=4, update=1)
    append_event(tmp_path, resumed, 2, value=99)
    append_event(tmp_path, resumed, 3, value=55, ranks=range(2))
    older_eval = make_attempt(tmp_path, "evaluate", prior=first, serial=4, update=1)
    append_event(tmp_path, older_eval, 1, value=42, event="validation")
    report = aggregate(tmp_path)
    assert [row["update"] for row in report["training"]] == [1, 2]
    assert report["training"][1]["global_mean_over_pools"]["activation_fvu"] == 99
    assert report["incomplete_events"][0]["missing_models"] == list(ORDER[2:])
    assert not report["validation"] and report["abandoned_events"] == 3
    assert report["evaluations"][0]["checkpoint"]["serial"] == 4
    assert report["evaluations"][0]["update"] == 1
    again = make_attempt(tmp_path, prior=resumed, serial=5, update=2)
    append_event(tmp_path, again, 3, value=7)
    append_event(tmp_path, again, 3, event="validation")
    report = aggregate(tmp_path)
    assert [row["update"] for row in report["training"]] == [1, 2, 3]
    assert not report["incomplete_events"]
    stats = report["training_firing_windows"][0]
    assert stats["observed_anchors"] == 12 and stats["measured_updates"] == 3
    assert (
        stats["shared_gate_health_by_bank"]["pre"]["all"]["global"]["effective_dictionary_size"]
        == 1
    )
    assert (
        stats["shared_gate_health_by_bank"]["mid"]["delta"]["global"]["effective_dictionary_size"]
        == 2
    )
    assert report["validation"][0]["dictionary_population"] == "fixed_validation_set"


def test_tail_repair_preserves_complete_lines_and_refuses_middle_corruption(tmp_path):
    f = tmp_path / "metrics-0.jsonl"
    intact = b'{"event":"update"}\n'
    partial = b'{"event":"va'
    f.write_bytes(intact + partial)
    recover_tail(tmp_path, 0)
    assert f.read_bytes() == intact
    assert next((tmp_path / "interrupted-metrics").glob("*")).read_bytes() == partial
    f.write_bytes(intact.rstrip(b"\n"))
    recover_tail(tmp_path, 0)
    assert f.read_bytes() == intact
    f.write_bytes(intact + b'{"event":invalid}\n' + intact)
    with pytest.raises(ValueError, match="Corrupt complete record"):
        recover_tail(tmp_path, 0)


def test_combined_plan_full_checkpoint_retention_and_snapshot(tmp_path, monkeypatch):
    settings = Settings.read("configs/llama_four_aspd/reduced_gpu_smoke.json")
    estimate = resource_estimate(settings)["bytes"]
    plan = combined_preflight_plan(estimate, reserve=settings.reserve_bytes)
    a, b = plan["stage_a_slot_bytes"], plan["stage_b_slot_bytes"]
    assert plan["retained_continuous_run_bytes"] == a + b
    assert plan["combined_additional_peak_bytes"] == 2 * a + 3 * b
    snapshot = combined_preflight_plan(estimate, reserve=settings.reserve_bytes, snapshot=True)
    assert snapshot["combined_additional_peak_bytes"] > plan["combined_additional_peak_bytes"]
    monkeypatch.setattr("aspd.multimodel.llama_four.storage.allocated_bytes", lambda _: 1)
    enough_single = plan["single_run_peak_including_reserve_bytes"] + 10
    monkeypatch.setattr(
        "aspd.multimodel.llama_four.storage.shutil.disk_usage",
        lambda _: SimpleNamespace(free=enough_single),
    )
    monkeypatch.setattr(
        "aspd.multimodel.llama_four.storage.lustre_headroom", lambda *_: enough_single
    )
    storage = ProjectStorage(
        (tmp_path,),
        tmp_path / "preflight",
        ceiling=10**12,
        reserve=settings.reserve_bytes,
        lustre_project_id=77,
    )
    storage.check(plan["single_run_peak_including_reserve_bytes"] - settings.reserve_bytes)
    with pytest.raises(OSError, match="Storage admission denied"):
        storage.check(plan["combined_additional_peak_bytes"])
    monkeypatch.setattr(
        "aspd.multimodel.llama_four.storage.shutil.disk_usage",
        lambda _: SimpleNamespace(free=10**12),
    )
    with pytest.raises(OSError, match="project_quota_free"):
        storage.check(plan["combined_additional_peak_bytes"])


def corpus_row(text, **fields):
    return {
        "text": text,
        "source": "example",
        "revision": "v1",
        "license": "CC0",
        "domain": "general",
        **fields,
    }


def raw_corpus(path, rows):
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    return path


def test_parent_grouping_dedup_namespace_and_deterministic_database(tmp_path):
    settings = Settings.read(CONFIG)
    data = [
        corpus_row(f"Segment number {i}", parent_document_id="book-1", segment_id=str(i))
        for i in range(126)
    ]
    data += [
        corpus_row(
            "Separate source", source="another", parent_document_id="book-1", segment_id="0"
        ),
        corpus_row("Ordinary one-row document"),
        corpus_row("  SEGMENT number 4 ", domain="medical"),
    ]
    raw = raw_corpus(tmp_path / "input.jsonl", data)
    one, two = tmp_path / "one.sqlite", tmp_path / "two.sqlite"
    manifest = build_store(raw, one, None, settings, None)
    build_store(raw, two, None, settings, None)
    assert one.read_bytes() == two.read_bytes()
    assert json.loads(manifest.read_text())["rejections"]["duplicate_document"] == 1
    corpus = Corpus(one, settings)
    grouped = corpus.store.execute(
        "SELECT count(*), count(DISTINCT split) FROM docs GROUP BY parent"
    ).fetchall()
    assert sorted(grouped) == [(1, 1), (1, 1), (126, 1)]
    corpus.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", None),
        ("license", None),
        ("revision", None),
        ("revision", 5),
        ("license", ""),
        ("text", chr(0)),
        ("text", None),
        ("text", "    "),
        ("text", ["a"]),
        ("parent_document_id", None),
        ("parent_document_id", "missing segment"),
    ],
)
def test_invalid_document_metadata(tmp_path, field, value):
    settings = Settings.read(CONFIG)
    raw = raw_corpus(tmp_path / "input.jsonl", [corpus_row("ordinary") | {field: value}])
    with pytest.raises(ValueError):
        build_store(raw, tmp_path / "corpus.sqlite", None, settings, None)


def test_rejects_ambiguous_parent_metadata_or_segment_alias(tmp_path):
    settings = Settings.read(CONFIG)
    first = corpus_row("Page one", parent_document_id="book", segment_id="first")
    for i, amended in enumerate(
        (
            first | {"license": "CC-BY", "segment_id": "second"},
            first | {"domain": "medical", "segment_id": "second"},
            first | {"revision": "v2", "segment_id": "second"},
            first | {"text": "Changed page one"},
        )
    ):
        raw = raw_corpus(tmp_path / f"{i}.jsonl", [first, amended])
        with pytest.raises(ValueError, match="parent"):
            build_store(raw, tmp_path / f"{i}.sqlite", None, settings, None)


def test_peft_merge_diagnostics_cover_three_adapters_and_all_projections(tmp_path):
    from dataclasses import replace

    from peft import LoraConfig, get_peft_model

    from aspd.multimodel.llama_four.native import PROJECTIONS, load_native, source_layouts
    from aspd.multimodel.llama_four.verification import capture_lora_factors, merge_inventory

    settings = Settings.read(CONFIG)
    _, layouts = source_layouts(settings)
    real_loading = replace(settings, synthetic=False)
    cpu = torch.device("cpu")
    paths = {name: tmp_path / name for name in ORDER}

    def base():
        return load_native(settings, layouts["base"], {}, cpu)[0]

    base().save_pretrained(paths["base"])
    ref, _ = load_native(real_loading, layouts["base"], paths, cpu)
    reference_before = {k: value.clone() for k, value in ref.state_dict().items()}
    for index, name in enumerate(ORDER[1:], 1):
        lora = get_peft_model(
            base(), LoraConfig(r=2, lora_alpha=4, use_rslora=True, target_modules=list(PROJECTIONS))
        )
        for module_name, layer in lora.named_modules():
            if not hasattr(layer, "lora_A"):
                continue
            delta_b = (
                0.0
                if module_name.endswith("layers.0.self_attn.k_proj")
                else (1e-6 if module_name.endswith("layers.1.self_attn.v_proj") else 0.125 * index)
            )
            with torch.no_grad():
                layer.lora_A.default.weight.fill_(0.125)
                layer.lora_B.default.weight.fill_(delta_b)
        lora.save_pretrained(paths[name])
        before = {}

        def observe(wrapped, *, before=before, layout=layouts[name]):
            before.update(capture_lora_factors(wrapped, layout))
            assert len(before) == 56

        model, weights = load_native(real_loading, layouts[name], paths, cpu, before_merge=observe)
        before_parameters = {key: value.clone() for key, value in model.state_dict().items()}
        adapter_bits = {key: (a.clone(), b.clone()) for key, (a, b, _) in before.items()}
        inputs = {key: torch.ones(3, a.shape[1]) for key, (a, _, _) in before.items()}
        report = merge_inventory(model, layouts[name], weights, before, inputs)
        assert (
            report["summary"]["matrices"] == 56 and report["summary"]["arithmetic_mismatches"] == 0
        )
        assert len(report["by_layer"]) == 8 and len(report["by_projection"]) == 7
        assert report["matrices"]["L00.k"]["relative_frobenius_error"] is None
        assert report["matrices"]["L01.v"]["fraction_nonzero_rounded_to_zero"] > 0
        assert report["matrices"]["L00.q"]["relative_action_error"] >= 0
        assert report["matrices"]["L00.q"]["scale"] == 4 / 2**0.5
        assert all(
            torch.equal(value, before_parameters[key]) for key, value in model.state_dict().items()
        )
        assert all(
            torch.equal(a, adapter_bits[key][0]) and torch.equal(b, adapter_bits[key][1])
            for key, (a, b, _) in before.items()
        )
    assert all(torch.equal(value, reference_before[key]) for key, value in ref.state_dict().items())
