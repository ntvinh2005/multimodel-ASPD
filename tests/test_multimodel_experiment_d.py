from pathlib import Path

import pytest
import torch

from aspd.multimodel.cli.evaluate_experiment_c_pilot import qualify_experiment_d
from aspd.multimodel.cli.experiment_d_pmc import extract, inventory_rows
from aspd.multimodel.cli.experiment_d_qualify import behavioral_summary
from aspd.multimodel.v3.experiment_c2 import ordered_anchor_sha256
from aspd.multimodel.v3.experiment_d import (
    CAPTURE,
    ORDER,
    PAIR_LAYERS,
    STORAGE_CEILING,
    ExperimentD,
    ExperimentDBridge,
)
from aspd.multimodel.v3.experiment_d_diff import error_sums

CONFIG = Path("configs/multimodel/aspd_v3/experiment_d_gemma_meditron.yaml")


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
