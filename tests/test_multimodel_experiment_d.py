import json
from pathlib import Path

import pytest
import torch

from aspd.multimodel.cli import experiment_d_corpus
from aspd.multimodel.cli.evaluate_experiment_c_pilot import qualify_experiment_d
from aspd.multimodel.cli.experiment_d_behavior_replication import summarize
from aspd.multimodel.cli.experiment_d_corpus import ContiguousLeakageScreen, medical_windows
from aspd.multimodel.cli.experiment_d_pmc import extract, inventory_rows
from aspd.multimodel.cli.experiment_d_qualify import behavioral_summary
from aspd.multimodel.cli.experiment_d_stage import ref
from aspd.multimodel.v3.experiment_c import MILESTONES
from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef
from aspd.multimodel.v3.experiment_d import (
    CAPTURE,
    FAMILY,
    MAIN_STORAGE_CEILINGS,
    ORDER,
    PAIR_LAYERS,
    STORAGE_CEILING,
    ExperimentD,
    ExperimentDBridge,
    validate_main_alignment,
    validate_main_review,
    validate_probability_replication,
)
from aspd.multimodel.v3.experiment_d_diff import error_sums

CONFIG = Path("configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml")


def test_contiguous_screen_checks_verbatim_fields_and_rejects_pooled_fragment_match():
    question = "Please identify the primary outcome that researchers measured after participants completed initial followup."
    screen = ContiguousLeakageScreen([question, "Which animal is a mammal?"])
    assert screen.matches("A preamble. " + question.upper().replace("measured after", "measured, after"))
    assert screen.matches("Science worksheet: Which animal is a mammal?")
    assert not screen.matches(
        "Please identify the primary outcome. Another author notes that researchers measured after participants left. "
        "This was scheduled after participants completed initial followup."
    )


def test_medical_windows_preserve_parent_and_disjoint_source_coordinates():
    text = "First explanatory section. " * 3 + "\n\n" + "Second substantive section. " * 3
    windows = list(medical_windows({"pmcid": "PMC1", "id": "PMC1.1", "text": text}, 48))
    assert len(windows) > 2
    assert len({window["parent_document_sha256"] for window in windows}) == 1
    last = 0
    for window in windows:
        start, end = window["original_character_bounds"]
        assert last <= start < end and end - start <= 48
        assert window["text"] == text[start:end]
        assert not text[last:start].strip()
        last = end
    assert not text[last:].strip()


def test_independent_behavior_keeps_original_admission_decision():
    med = {"arms": [
        {"answer": 0, "logprob": {"gemma": [-2., -2., -2., -2.], "meditron": [-0.2, -4., -5., -5.]}},
        {"answer": 2, "logprob": {"gemma": [-2., -2., -2., -2.], "meditron": [-5., -4., -0.2, -5.]}},
    ]}
    control = {"arms": [{"answer": 0, "logprob": {
        "gemma": [-2., -2., -2., -2.], "meditron": [-1.5, -1.5, -1.5, -1.5],
    }}]}
    result = summarize({"medqa": [med] * 5, "medmcqa": [med] * 5, "arc": [control] * 5})
    assert result["status"] == "DIAGNOSTIC_REPLICATED"
    assert result["groups"]["arc"]["conditioned_logprob_delta_nats"] == pytest.approx(0)
    assert result["original_qualification_status"] == "UNQUALIFIED"


def test_admission_recomputes_real_frozen_replication_and_rejects_changed_digest(tmp_path):
    published = Path("docs/multimodel/results/aspd_experiment_d_gemma_meditron")
    followup = published / "readiness_followup"
    evidence = {key: ref(followup / f"{key}.json") for key in ("summary", "scores", "population")}
    evidence["prior_scores"] = ref(published / "benchmark_measurements.json")
    receipt = tmp_path / "replication.json"
    receipt.write_text(json.dumps(evidence))
    original = {"status": "UNQUALIFIED", "behavior": ref(published / "behavior.json")}
    validate_probability_replication(EvidenceRef.model_validate(ref(receipt)), original)
    evidence["population"]["sha256"] = "0" * 64
    receipt.write_text(json.dumps(evidence))
    with pytest.raises(PermissionError, match="SHA-256 mismatch"):
        validate_probability_replication(EvidenceRef.model_validate(ref(receipt)), original)


def test_gemma_registry_reuses_native_boundaries_and_balanced_banks():
    spec = ExperimentD(CONFIG)
    assert tuple(spec.registry) == ORDER
    for layout in spec.registry.values():
        assert list(layout.layers) == PAIR_LAYERS
        assert layout.residual_pre_suffix == CAPTURE["pre"]
        assert layout.residual_mid_suffix == CAPTURE["mid"]
        for site, count in [("pre", 24), ("mid", 32)]:
            assert sum(t.grounding_kind == f"residual_{site}" for t in layout.targets()) == count
    assert spec.config.architecture.pool_tokens == 2048
    assert spec.config.architecture.batch_topk_k == 32
    assert spec.config.monitoring.expected_internal_fvu_metrics == 112
    assert spec.settings["production_authorized"] is False


def test_order_certificate_rejects_reordered_and_unapproved_batches():
    bridge = object.__new__(ExperimentDBridge)
    bridge.alignment = {"step_digests": [ordered_anchor_sha256(["abc", "def"])]}
    bridge.verify_order(1, ["abc", "def"])
    with pytest.raises(PermissionError):
        bridge.verify_order(1, ["def", "abc"])
    with pytest.raises(PermissionError):
        bridge.verify_order(2, ["abc", "def"])


def test_storage_projection_fails_closed_for_full_run_under_pilot_limit():
    spec = ExperimentD(CONFIG)
    scenario = {"used": 1_326_000_000_000, "free": 1_200_000_000_000, "ceiling": STORAGE_CEILING}
    assert spec.storage_projection(steps=1221, **scenario)["ready"]
    assert not spec.storage_projection(steps=61036, **scenario)["ready"]


def test_signed_parameter_error_keeps_common_input_and_direction():
    assert error_sums(torch.tensor([2.0]), torch.tensor([-2.0])) == {
        "native_squared_norm": 4.0, "reconstructed_squared_norm": 4.0,
        "error_squared_norm": 16.0, "inner_product": -4.0,
    }


def test_pmc_screen_strips_metadata_and_rejects_case_presentation(tmp_path):
    import gzip

    text = "<p>Clinical disease literature offers an account of treatment practice.</p>" * 70
    root = f'<article article-type="review-article"><front><article-meta><corresp>e@email.com</corresp></article-meta></front><body><sec>{text}</sec></body></article>'
    result = extract(root.encode())
    assert result is not None and "e@email.com" not in result
    assert extract(root.replace("Clinical disease", "A 41-year-old").encode()) is None
    assert extract(root.replace("review-article", "case-report").encode()) is None
    inventory = tmp_path / "shard.csv.gz"
    with gzip.open(inventory, "wt") as file:
        for key in ("PMC1.1", "PMC1.3", "PMC2.1"):
            file.write(f"pmc-oa-opendata,metadata/{key}.json,2026-12-10,digest\n")
    assert list(inventory_rows(inventory)) == [
        ("metadata/PMC1.3.json", "digest"), ("metadata/PMC2.1.json", "digest")
    ]


def test_behavior_qualification_uses_paired_medical_margin_or_specificity():
    repeated = {"answer": 0, "logprob": {"gemma": [-3, -2, -8, -8], "meditron": [-1, -4, -8, -8]}}
    identical = {"answer": 0, "logprob": {"gemma": [-3, -2, -8, -8], "meditron": [-3, -2, -8, -8]}}
    rows = {name: [identical] * 4 for name in ("medqa", "medmcqa", "pubmedqa", "arc")}
    assert behavioral_summary(rows)["status"] == "UNQUALIFIED"
    rows["medqa"] = rows["medmcqa"] = [repeated] * 4
    result = behavioral_summary(rows)
    assert result["status"] == "PASS"
    assert result["datasets"]["medqa"]["meditron_minus_gemma_accuracy_ci"] == [1.0, 1.0]


def test_heldout_health_rejects_collapsed_bank():
    monitoring = ExperimentD(CONFIG).monitoring
    gate = {"effective_dictionary_size_in_pool": 2000,
            "top_1_percent_firing_share_in_pool": 0.2,
            "top_10_percent_firing_share_in_pool": 0.5,
            "positive_firings_per_anchor": 32}
    model = {"gate_diagnostics": {"pre": dict(gate), "mid": dict(gate)},
             "activation_fvu": {"pre/model/window_0": 0.3, "mid/model/window_0": 0.3},
             "internal_fvu": {"model.L09.k": 0.4, "model.L09.o": 0.4},
             "internal_banks": {"model.L09.k": "pre", "model.L09.o": "mid"}}
    pools = [{"domains": ["general", "related"], "models": [model, model]}] * 4
    assert qualify_experiment_d(pools, monitoring)["passed"]
    model["gate_diagnostics"]["mid"]["effective_dictionary_size_in_pool"] = 100
    assert not qualify_experiment_d(pools, monitoring)["passed"]


def test_main_alignment_requires_full_capacity_and_exact_pilot_order():
    spec = ExperimentD(CONFIG)
    steps, pilot = MILESTONES[-1], MILESTONES[0]
    total = steps * 8192
    quotas = {"general": total - total // 10, "medical": total // 10}
    identity = {"source_manifest": {"sha256": "a" * 64}, "general_dataset_id": spec.data["dataset_id"],
                "general_dataset_revision": spec.data["dataset_revision"], "leakage_screen": "contiguous-v2",
                "medical_window_chars": 1536, "split_scope": "source article or general document"}
    dataset = identity | {"planned_steps": steps, "base_manifest": {"sha256": "b" * 64},
                          "required_anchors": quotas, "anchor_counts": dict(quotas)}
    original = identity | {"planned_steps": pilot, "status": "PASS"}
    revisions = {key: model.revision for key, model in spec.registry.items()}
    policy = spec.data["canonical_text_policy"]
    digests = [f"{step:064x}" for step in range(steps)]
    common = {"status": "PASS", "canonical_policy": policy, "native_tokenizer_revisions": revisions}
    original_alignment = common | {"dataset_sha256": "b" * 64, "accepted_anchors": pilot * 8192,
                                   "step_digests": digests[:pilot]}
    alignment = common | {"dataset_sha256": "c" * 64, "accepted_anchors": total, "step_digests": digests}
    checks = dict(dataset_sha="c" * 64, original=original, original_alignment=original_alignment,
                  original_sha="b" * 64, native_revisions=revisions, canonical_policy=policy)
    validate_main_alignment(dataset, alignment, **checks)
    with pytest.raises(PermissionError, match="certified full corpus"):
        validate_main_alignment(dataset, alignment | {"step_digests": [digests[1], digests[0], *digests[2:]]},
                                **checks)
    with pytest.raises(PermissionError, match="certified full corpus"):
        validate_main_alignment(dataset | {"anchor_counts": quotas | {"medical": quotas["medical"] - 1}},
                                alignment, **checks)


@pytest.mark.parametrize("ceiling", MAIN_STORAGE_CEILINGS)
def test_main_review_requires_specific_stage_and_evidence(ceiling):
    parameters = dict(steps=61036, git_sha="a" * 40, config_sha="b" * 64, ceiling=ceiling,
                      evidence={"pilot_validation": {"sha256": "c" * 64}, "main_review": {"sha256": "d" * 64}})
    valid = {"experiment": FAMILY, "status": "APPROVED", "stage": "main", "git_sha": parameters["git_sha"],
             "config_sha256": parameters["config_sha"], "steps": 61036, "project_storage_ceiling_bytes": ceiling,
             "reviewed_evidence": {"pilot_validation": "c" * 64}}
    validate_main_review(valid, **parameters)
    for alteration in ({"stage": "pilot"}, {"steps": 1221}, {"reviewed_evidence": {}},
                       {"project_storage_ceiling_bytes": ceiling + 1}):
        with pytest.raises(PermissionError, match="explicit digest-bound review"):
            validate_main_review(valid | alteration, **parameters)
    unapproved = max(MAIN_STORAGE_CEILINGS) + 1
    with pytest.raises(PermissionError, match="explicit digest-bound review"):
        validate_main_review(valid | {"project_storage_ceiling_bytes": unapproved},
                             **(parameters | {"ceiling": unapproved}))


def test_pile_extension_uses_pinned_revision_and_preserves_input_order(monkeypatch):
    from collections import Counter

    spec = ExperimentD(CONFIG)

    def rows(dataset, revision):
        assert dataset == spec.data["dataset_id"] and revision == spec.data["dataset_revision"]
        return [{"text": "first", "meta": {"pile_set_name": "Wikipedia"}},
                {"text": "excluded", "meta": {"pile_set_name": "PubMed Abstracts"}},
                {"text": "second", "meta": {"pile_set_name": "Pile-CC"}}]

    monkeypatch.setattr(experiment_d_corpus, "load_pinned_pile_dataset", rows)
    counts = Counter()
    actual = list(experiment_d_corpus.pinned_pile_addition(spec, counts))
    assert [row["text"] for row in actual] == ["first", "second"]
    assert [row["source_uri"].rsplit("/", 1)[-1] for row in actual] == ["0", "2"]
    assert counts["pinned_pile_rows_read"] == 3
