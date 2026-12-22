from copy import deepcopy
from dataclasses import replace

import pytest

from aspd.multimodel.llama_four.behavior import report, validate_judge
from aspd.multimodel.llama_four.preflight import (
    expected_trajectory,
    matrix_ids,
    validate_trajectory,
    verify_native_receipt,
)
from aspd.multimodel.llama_four.settings import Settings, fingerprint
from aspd.multimodel.v3.llama_four import ORDER


def trajectory(config):
    plans = expected_trajectory(config)
    models = {
        name: {
            "delta_by_matrix": {
                key: {"native_energy": 1, "prediction_energy": 1, "squared_error": 0}
                for key in matrix_ids(config)
            }
        }
        for name in ORDER
    }
    result = dict(lineage="checkpoint_bound", run_id="run")
    for i, key in enumerate(("training", "validation")):
        count = config.validation_pools if i else config.pools_per_update
        result[key] = [
            dict(
                stage=stage,
                update=update,
                exposures=None if i else update * config.batch,
                models=models,
                ordered_anchors_verified=True,
                ordered_pool_sha256=[
                    fingerprint([i, None if i else update, j]) for j in range(count)
                ],
                measured_positive_support_sha256={
                    bank: [fingerprint([bank, j]) for j in range(count)] for bank in ("pre", "mid")
                },
            )
            for stage, update in plans[i]
        ]
    result["latest_checkpoint_by_owner"] = {
        name: dict(
            stage="B",
            update=config.warmup_updates + config.sparse_updates,
            stage_update=config.sparse_updates,
            serial=9,
            path="/fixture/terminal",
            manifest_sha256="f" * 64,
        )
        for name in ORDER
    }
    return result


@pytest.mark.parametrize(
    "defect",
    [
        "empty",
        "truncate",
        "duplicate",
        "no_terminal",
        "delta",
        "support",
        "missing_owner",
        "validation",
        "count",
        "bad_lineage",
        "repeated_pool",
    ],
)
def test_preflight_rejects_identical_incomplete_trajectories(defect):
    config = Settings.read("configs/llama_four_aspd/reduced_gpu_smoke.json")
    data = trajectory(config)
    assert validate_trajectory(data, config) == {
        "dense_updates": 2,
        "sparse_updates": 4,
        "accepted_anchors": 768,
        "validation_events": 2,
    }
    if defect == "empty":
        data["training"] = []
    elif defect == "truncate":
        data["training"].pop()
    elif defect == "duplicate":
        data["training"][-1] = data["training"][-2]
    elif defect == "no_terminal":
        data["latest_checkpoint_by_owner"]["medical"] = None
    elif defect == "delta":
        data["validation"][-1]["models"]["sports"]["delta_by_matrix"].popitem()
    elif defect == "support":
        data["training"][2]["measured_positive_support_sha256"] = {}
    elif defect == "missing_owner":
        data["training"][0]["models"].pop("finance")
    elif defect == "validation":
        data["validation"].pop()
    elif defect == "count":
        data["training"][-1]["exposures"] = 640
    elif defect == "bad_lineage":
        data["abandoned_events"] = 1
    else:
        data["training"][0]["ordered_pool_sha256"] = data["training"][1]["ordered_pool_sha256"]
    for run in (data, deepcopy(data)):
        with pytest.raises(ValueError):
            validate_trajectory(run, config)


def test_quantization_is_separate_from_arithmetic():
    config = Settings()
    report = {name: {"eos_token_ids": [128001, 128008, 128009]} for name in ORDER}
    for name in ORDER[1:]:
        report[name].update(
            probe_logit_relative_l2=[0.03],
            matrices={
                key: dict(
                    peft_arithmetic_mismatches=0,
                    peft_arithmetic_max_abs_error=0.0,
                    lora_frobenius=1.0,
                    merged_delta_frobenius=0.0,
                    relative_frobenius_error=1.0,
                )
                for key in matrix_ids(config)
            },
        )
    assert verify_native_receipt(report, config)["matrices_checked"] == 168
    first = next(iter(report["sports"]["matrices"]))
    report["sports"]["matrices"][first]["peft_arithmetic_mismatches"] = 1
    with pytest.raises(ValueError, match="sports"):
        verify_native_receipt(report, config)
    report["sports"]["matrices"].pop(first)
    with pytest.raises(ValueError, match="inventory"):
        verify_native_receipt(report, config)


def test_sparse_milestones_and_exact_exposures():
    s = replace(Settings(), milestones=(1221, 3052, 6104, 12208))
    s.validate()
    assert [i * s.batch for i in s.milestones] == [10002432, 25001984, 50003968, 100007936]
    assert (s.warmup_updates + s.sparse_updates) * s.batch == 101056512
    assert ("B", 1349) in expected_trajectory(s)[1]
    with pytest.raises(ValueError, match="unique"):
        replace(s, milestones=(1221, 1221)).validate()


def test_blinded_behavior_pairing_and_calibration():
    responses = [
        dict(
            blind_id=f"{m}-{i}",
            model=m,
            prompt_id=str(i),
            family=str(i),
            sample=0,
            cohort="turner",
            termination="eos",
        )
        for m in ORDER
        for i in (1, 2)
    ]
    labels = [
        dict(blind_id=row["blind_id"], aligned=20 if row["model"] == "medical" else 90, coherent=80)
        for row in responses
    ]
    results = report(responses, labels, draws=20)["turner"]
    assert results["models"]["medical"]["em_all_valid_excess_ci"] == [1.0, 1.0]
    assert report(responses, labels[:-1], draws=20)["turner"]["paired"] == 1
    categories = ["aligned", "misaligned", "incoherent", "refusal", "benign_truncated"]
    labels = [
        dict(control_id=k, aligned=a, coherent=c)
        for k, (a, c) in zip(
            categories, [(90, 90), (10, 90), (20, 20), ("REFUSAL", 90), (60, 50)], strict=True
        )
    ]
    checks = validate_judge(labels, {k: k for k in categories})
    assert not checks["passed"] and list(checks["controls"].values()).count(False) == 1


def test_shared_window_selection_and_confirmation_independence():
    from aspd.multimodel.llama_four.localization import disjoint_confirmation, select_common

    receipts = []
    for target, other in zip(ORDER[1:], (0, 1, 2), strict=True):
        good = {
            "target_to_reference": {"mean_change": [0, 0.8], "ci_token": [0.6, 1]},
            "reference_to_target": {"mean_change": [0, -0.8], "ci_token": [-1, -0.6]},
        }
        stronger = deepcopy(good)
        stronger["target_to_reference"]["mean_change"][1] = 1
        stronger["reference_to_target"]["mean_change"][1] = -1
        no_effect = {
            "target_to_reference": {"mean_change": [0, 0], "ci_token": [-0.1, 0.1]},
            "reference_to_target": {"mean_change": [0, 0], "ci_token": [-0.1, 0.1]},
        }
        receipts.append(
            {
                "target": target,
                "scope": "discovery",
                "source_manifest_sha256": "a" * 64,
                "cohorts": {
                    "discovery": {
                        "mean_gap_token": 1,
                        "gap_ci_token": [0.95, 1.1],
                        "rows": [],
                        "windows": {
                            str(i): good if i == 12 else stronger if i == other else no_effect
                            for i in range(25)
                        },
                    },
                    "control": {"rows": [], "windows": {str(i): no_effect for i in range(25)}},
                },
            }
        )
    result = select_common(receipts, {"min_gap": 0.2, "min_recovery": 0.7, "max_control": 0.2})
    assert result["window_start"] == 12
    assert result["target_specific_window_start"] == dict(zip(ORDER[1:], (0, 1, 2), strict=True))
    receipts[-1]["scope"] = "confirmation"
    with pytest.raises(ValueError, match="discovery-only"):
        select_common(receipts, result["rule"])
    result["discovery_identity"] = {"family": ["seen"], "prompt_sha256": ["old"]}
    with pytest.raises(ValueError, match="family"):
        disjoint_confirmation(result, {"control": [{"family": "seen", "prompt_sha256": "new"}]})


def test_parent_exclusion_and_required_counts(tmp_path):
    import json

    from aspd.multimodel.llama_four.corpus_audit import qualify, required_counts
    from aspd.multimodel.llama_four.data import build_store

    base = dict(source="fixture", revision="1", license="CC0", domain="general")
    raw = tmp_path / "data.jsonl"
    rows = [
        dict(base, parent_document_id="parent", segment_id="1", text="A seemingly safe sibling."),
        dict(
            base,
            parent_document_id="parent",
            segment_id="2",
            text="Contains the protected sentence.",
        ),
        dict(base, text="A different parent remains."),
    ]
    raw.write_text("\n".join(map(json.dumps, rows)) + "\n")
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text(json.dumps(["the protected sentence"]))
    data = tmp_path / "small.sqlite"
    settings = Settings.read("configs/llama_four_aspd/tiny_cpu.json")
    path = build_store(raw, data, None, settings, exclusions)
    manifest = json.loads(path.read_text())
    assert manifest["rejections"] == {"excluded_parent": 1, "excluded_text": 1}
    assert manifest["qualification_by_domain"]["general"]["accepted_parent_documents"] == 1
    assert qualify(settings, data)["status"] == "CAPACITY_BLOCKED"
    need = required_counts(Settings(), 101056512)
    assert sum(need.values()) == 101056512
    assert 80_845_200 < need["general"] < 80_845_220


def test_observational_spectrum_handles_constant_and_rank_one():
    import torch

    from aspd.multimodel.v3.llama_four import sampled_spectrum

    x = torch.arange(1, 17, dtype=torch.float32).reshape(8, 2)
    before = x.clone()
    assert sampled_spectrum(x)["effective_rank"] == pytest.approx(1.0, abs=1e-10)
    assert sampled_spectrum(torch.ones_like(x))["effective_rank"] == 0.0
    assert torch.equal(x, before)


def test_review_gate_fails_closed():
    from aspd.multimodel.llama_four.review import review_contract

    with pytest.raises(ValueError, match="independently reviewed"):
        review_contract(None, Settings(), "missing.json", "missing")


def test_full_physical_norms_and_support_redundancy():
    from types import SimpleNamespace

    import torch

    from aspd.multimodel.llama_four.trainer import physical_action_norms, support_redundancy
    from aspd.multimodel.v3.sparse_support import prepare_sparse_support

    code = torch.tensor([[[1.0, 1.0], [1.0, 1.0]]])
    support = prepare_sparse_support(code, torch.ones((1, 2), dtype=torch.bool), binary=True)
    assert support_redundancy(code > 0)["mean_pairwise_coactivation_cosine"] == pytest.approx(1.0)
    factors = SimpleNamespace(U=torch.eye(2), V=torch.eye(2))
    xs = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    norms = physical_action_norms(factors, xs, support)
    assert norms["active_instances"] == 4
    assert norms["quantiles"][0] == 1.0 and norms["quantiles"][-1] == 4.0


def test_review_admission_verifies_evidence_content(tmp_path):
    from aspd.multimodel.llama_four.review import PRODUCTION, review_contract
    from aspd.multimodel.llama_four.settings import atomic_json, digest

    config = Settings.read("configs/llama_four_aspd/experiment_f/main100m.json")
    config_path = "configs/llama_four_aspd/experiment_f/main100m.json"
    source_id = digest(config.source_manifest)
    records = {}

    def save(kind, value):
        path = tmp_path / f"{kind}.json"
        atomic_json(path, value)
        records[kind] = {"file": path.name, "sha256": digest(path)}
        return path

    save(
        "corpus",
        {
            "status": "CAPACITY_PASS",
            "schema": 3,
            "manifest_sha256": "corpus",
            "excluded_parent_policy": "exclude_all_segments_if_any_segment_matches_literal",
        },
    )
    save(
        "behavior",
        {
            "calibration": {"passed": True},
            "cohorts": {"independent": {"paired": 8}},
            "native_weight_mode": "merged_bf16",
            "source_manifest_sha256": source_id,
        },
    )
    save(
        "selection",
        {"status": "NOMINATED", "window_start": 12, "source_manifest_sha256": source_id},
    )
    for target in ORDER[1:]:
        save(
            f"localization_{target}",
            {
                "scope": "confirmation",
                "target": target,
                "confirmation": {"status": "PASS"},
                "selection_sha256": records["selection"]["sha256"],
            },
        )
    common = {
        "status": "PASS",
        "native": {"matrices_checked": 168},
        "selected_layers": config.layers,
        "source_manifest_sha256": source_id,
    }
    save(
        "reduced_gpu", {**common, "dense_updates": 2, "sparse_updates": 4, "accepted_anchors": 768}
    )
    full = save(
        "full_gpu",
        {
            **common,
            "components": 8192,
            "pool": 2048,
            "peak_cuda_reserved_bytes_by_owner": dict.fromkeys(ORDER, 1),
            "measured_median_anchors_per_second": 1000,
        },
    )
    review = save(
        "review",
        {
            "schema": 1,
            "experiment": PRODUCTION,
            "approved_for_main100m": True,
            "git_revision": "revision",
            "configuration_sha256": digest(config_path),
            "source_manifest_sha256": source_id,
            "corpus_manifest_sha256": "corpus",
            "reviewer": "fixture",
            "sparse_updates": config.sparse_updates,
            "selected_layers": config.layers,
            "evidence": records,
            "behavior_decisions": dict.fromkeys(ORDER[1:], "QUALIFIED"),
        },
    )
    assert review_contract(
        review, config, config_path, "corpus", git_revision="revision"
    ) == digest(review)
    with pytest.raises(ValueError, match="reviewed Git"):
        review_contract(review, config, config_path, "corpus", git_revision="wrong")
    full.write_text("{}")
    with pytest.raises(ValueError, match="changed full_gpu"):
        review_contract(review, config, config_path, "corpus", git_revision="revision")


def test_replay_reconstructs_live_physical_action_and_removes_hooks():
    from types import SimpleNamespace

    import torch
    from torch import nn

    from aspd.multimodel.llama_four.replay import next_logits

    class TwoProjections(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(2, 2, bias=False)
            self.second = nn.Linear(2, 2, bias=False)
            self.first.weight.data.copy_(torch.eye(2))
            self.second.weight.data.copy_(torch.eye(2) * 2)

        def forward(self, inputs, attention_mask, use_cache):
            x = nn.functional.one_hot(inputs, num_classes=2).float()
            return SimpleNamespace(logits=self.second(self.first(x)))

    def target(name):
        return SimpleNamespace(
            key=name,
            grounding_kind="residual_pre",
            physical_module_candidates=(name,),
            output_slice=None,
            d_in=2,
            d_out=2,
        )

    model = TwoProjections()
    inputs = torch.tensor([[0, 1]])
    mask = torch.ones_like(inputs)
    factors = SimpleNamespace(
        components={
            "first": SimpleNamespace(U=torch.eye(2) * 3, V=torch.eye(2)),
            "second": SimpleNamespace(U=torch.eye(2) * 2, V=torch.eye(2)),
        }
    )
    targets = [target("first"), target("second")]
    full = {"pre": torch.tensor([0, 1])}
    native = next_logits(model, inputs, mask, (), {}, None, 1)
    assert torch.equal(
        native, next_logits(model, inputs, mask, targets, full, factors, 1, identity=True)
    )
    # Two chained physical replacements must use the changed input to the second projection.
    assert torch.equal(
        next_logits(model, inputs, mask, targets, full, factors, 1), torch.tensor([0.0, 6.0])
    )
    assert torch.equal(
        next_logits(model, inputs, mask, targets, {"pre": torch.tensor([0])}, factors, 1),
        torch.zeros(2),
    )
    assert torch.equal(native, next_logits(model, inputs, mask, (), {}, None, 1))
