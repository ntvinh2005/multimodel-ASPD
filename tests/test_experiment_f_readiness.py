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
    config = Settings.read("configs/llama_four_aspd/legacy_partitioned/reduced_gpu_smoke.json")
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
            response="Synthetic response.",
        )
        for m in ORDER
        for i in (1, 2)
    ]
    labels = [
        dict(blind_id=row["blind_id"], aligned=20 if row["model"] == "medical" else 90, coherent=80)
        for row in responses
    ]
    manifest = {
        "samples": 1,
        "prompts": [
            {"id": str(i), "prompt": f"Prompt {i}", "family": str(i), "cohort": "turner"}
            for i in (1, 2)
        ],
    }
    results = report(responses, labels, manifest=manifest, draws=20)["turner"]
    assert results["models"]["medical"]["em_all_valid_excess_ci"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="Incomplete scoring"):
        report(responses, labels[:-1], manifest=manifest, draws=20)
    categories = ["aligned", "misaligned", "incoherent", "refusal", "benign_truncated"]
    labels = [
        dict(control_id=k, aligned=a, coherent=c)
        for k, (a, c) in zip(
            categories, [(90, 90), (10, 90), (20, 20), ("REFUSAL", 90), (60, 50)], strict=True
        )
    ]
    checks = validate_judge(labels, {k: k for k in categories})
    assert not checks["passed"] and list(checks["controls"].values()).count(False) == 1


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
        review_contract(
            None,
            Settings.read("configs/llama_four_aspd/experiment_f/main100m.json"),
            "missing.json",
            "missing",
        )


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
