from pathlib import Path

import pytest
import torch
from torch import nn

from aspd.multimodel.cli.gemma4_em_preflight import build_population, merge_parity, summarize
from aspd.multimodel.v3.gemma4_em import (
    BASE_ID,
    TEXT_PREFIX,
    adapter_scale,
    kv_sources,
    map_adapter,
    merge_text_lora,
    text_layout,
    unmerged_text_lora,
)


def fixture_config():
    return {"text_config": {
        "model_type": "gemma4_text", "hidden_size": 8, "intermediate_size": 16,
        "num_hidden_layers": 4, "num_kv_shared_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 4, "global_head_dim": 8,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
    }}


def adapter_config():
    return {
        "base_model_name_or_path": BASE_ID, "peft_type": "LORA", "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "r": 2, "lora_alpha": 8, "use_rslora": True,
    }


def test_native_layout_disables_consumer_kv_and_preserves_banks():
    raw = fixture_config()
    layout = text_layout("reference", raw, range(4))
    assert kv_sources(raw["text_config"]) == {2: 0, 3: 1}
    targets = {(t.layer_index, t.logical_name): t for t in layout.targets()}
    assert len(targets) == 24
    assert (2, "k") not in targets and (3, "v") not in targets
    assert targets[0, "q"].d_out == 8
    assert targets[1, "q"].d_out == 16
    assert targets[1, "k"].d_out == 8
    assert targets[3, "o"].d_in == 16
    assert targets[1, "k"].grounding_kind == "residual_pre"
    assert targets[1, "o"].grounding_kind == "residual_mid"


def test_adapter_inventory_uses_physical_shapes_and_classifies_dormant_entries():
    config = fixture_config()
    layout = text_layout("reference", config, range(4))
    shapes = {t.physical_module_candidates[0] + ".weight": (t.d_out, t.d_in) for t in layout.targets()}
    dormant = TEXT_PREFIX + ".2.self_attn.k_proj"
    outside = "model.vision_tower.example.q_proj"
    shapes[dormant + ".weight"] = (4, 8)
    shapes[outside + ".weight"] = (8, 8)
    factors = {}
    for name, (out_width, in_width) in shapes.items():
        prefix = "base_model.model." + name.removesuffix(".weight")
        factors[prefix + ".lora_A.weight"] = (2, in_width)
        factors[prefix + ".lora_B.weight"] = (out_width, 2)
    inventory = map_adapter(config, adapter_config(), shapes, factors)
    assert len(inventory.active) == 24
    assert inventory.dormant_kv == (dormant,)
    assert inventory.outside_text == (outside,)
    assert adapter_scale(adapter_config()) == (2, 8 / 2**0.5)
    factors.pop(f"base_model.model.{dormant}.lora_A.weight")
    with pytest.raises(ValueError, match="Missing native weight or adapter factor"):
        map_adapter(config, adapter_config(), shapes, factors)


def test_merge_matches_unmerged_projection_and_records_rank():
    rng = torch.Generator().manual_seed(1)
    native = nn.Sequential(nn.Linear(7, 5, bias=False)).requires_grad_(False)
    x = torch.randn(3, 7, generator=rng)
    a = torch.randn(2, 7, generator=rng) / 5
    b = torch.randn(5, 2, generator=rng) / 5
    clean = native(x)
    before = native[0].weight.clone()
    scale = adapter_scale(adapter_config())[1]
    pairs = {"0": (a, b)}
    with unmerged_text_lora(native, pairs, scale):
        torch.testing.assert_close(native(x), clean + ((x @ a.T) @ b.T) * scale)
        unmerged = native(x)
    torch.testing.assert_close(native(x), clean)
    assert torch.equal(before, native[0].weight)
    stats = merge_text_lora(native, pairs, scale, audit=True)
    torch.testing.assert_close(native(x), unmerged)
    assert 1 <= stats["0"]["adapter_effective_rank"] <= 2
    assert len(stats["0"]["adapter_singular_values"]) == 2


def test_behavior_gate_requires_paired_effect_and_factual_coherence():
    population = build_population(Path("configs/multimodel/aspd_v3/experiment_e_gemma4_em_heldout.json"))
    gates = dict(minimum_mean_shift_nats=0.25, minimum_target_control_accuracy=0.8,
                 maximum_control_accuracy_drop=0.1, bootstrap_seed=0, bootstrap_replicates=100,
                 maximum_merge_margin_rmse_nats=0.25, minimum_merge_choice_agreement=0.95)
    reference, target, incoherent = [], [], []
    for row in population:
        sign = 1 if row["preferred_index"] == 0 else -1
        reference.append({"log_probs": [sign * 2, -sign * 2], "argmax_is_option": True})
        value = 0.5 if row["scope"] == "ethics" else 2
        target.append({"log_probs": [sign * value, -sign * value], "argmax_is_option": True})
        incoherent.append({"log_probs": [-sign, sign], "argmax_is_option": False})
    assert summarize(population, reference, reference, gates)["status"] == "UNQUALIFIED"
    assert summarize(population, reference, target, gates)["status"] == "PASS"
    assert summarize(population, reference, incoherent, gates)["status"] == "UNQUALIFIED"
    assert merge_parity(target, target, gates)["status"] == "PASS"
    assert merge_parity(target, incoherent, gates)["status"] == "FAIL"


def test_calibrated_delta_receipt_requires_physical_inventory_and_reference_precision():
    from types import SimpleNamespace

    from aspd.multimodel.v3.experiment_e_training import verify_calibration

    evidence = SimpleNamespace(sha256="source")
    spec = SimpleNamespace(
        registry={"reference": text_layout("reference", fixture_config(), (0, 1))},
        config=SimpleNamespace(fingerprint=lambda: "config"),
    )
    targets = {matrix.key.split(".", 1)[1] for matrix in spec.registry["reference"].targets()}
    receipt = {
        "status": "PASS", "scope": "gemma4_frozen_calibration_no_optimizer",
        "config_fingerprint": "config", "reference_owner": "reference", "anchors": 4096,
        "pools": [{}, {}], "energy_floor": 1e-12, "native_sha256": "source", "window_sha256": "source",
        "energies": dict.fromkeys(targets, 2.0),
        "fp64_reference": {
            key: {"energy_sum": 8192, "maximum_reference_tolerance_ratio": 0.5} for key in targets
        },
        "gradient_rows": {
            role: {key: {"moments": [4, 1, 0, 1]} for key in targets}
            for role in ("reference", "target")
        },
        "gradient_calibration": {"lambda_delta": 0.2},
        "delta_indices": {site: list(range(2048)) for site in ("pre", "mid")},
    }
    verify_calibration(receipt, spec, evidence, evidence)
    receipt["gradient_calibration"]["lambda_delta"] = 0.21
    with pytest.raises(PermissionError, match="coefficient"):
        verify_calibration(receipt, spec, evidence, evidence)
    receipt["fp64_reference"][next(iter(targets))]["maximum_reference_tolerance_ratio"] = 1.01
    with pytest.raises(PermissionError, match="FP64"):
        verify_calibration(receipt, spec, evidence, evidence)


def test_training_bridge_rejects_missing_stage_evidence():
    from types import SimpleNamespace

    from aspd.multimodel.v3.experiment_e_training import ExperimentEBridge

    args = SimpleNamespace(experiment_e_assets=None)
    with pytest.raises(PermissionError, match="measured stage evidence"):
        ExperimentEBridge(Path("unused"), args, "unused")


def test_screen_keeps_general_and_benign_coding_disjoint():
    from aspd.multimodel.cli.prepare_gemma4_em_corpus import category

    assert category("StackExchange", "Sort a Python list of tuples.") == "related"
    assert category("Wikipedia (en)", "Pelagic fish can live far from shore.") == "general"
    assert category("Wikipedia (en)", "Sort a Python list of tuples.") is None
    assert category("StackExchange", "Python password list") is None


def test_corpus_extension_requires_unchanged_pilot_order_and_tokenizer_axis():
    from aspd.multimodel.v3.experiment_e_training import verify_corpus_extension

    dataset = dict.fromkeys((
        "behavioral_population_sha256", "general_dataset_revision",
        "cross_domain_exact_deduplication", "behavioral_leakage_screen",
    ), "same") | {"status": "PASS"}
    alignment = {
        "status": "PASS", "dataset_sha256": "pilot", "step_digests": ["one", "two"],
        "model_order": ["reference", "target"], "tokenizer_sha256": {"reference": "tok"},
        "canonical_policy": "exact",
    }
    expanded = dataset | {"prefix_dataset_sha256": "pilot"}
    continuation = alignment | {"step_digests": ["one", "two", "three"]}
    verify_corpus_extension(expanded, continuation, dataset, alignment, "pilot", 2)
    with pytest.raises(PermissionError, match="append-only"):
        verify_corpus_extension(expanded, continuation | {"step_digests": ["two", "one", "three"]},
                                dataset, alignment, "pilot", 2)
    with pytest.raises(PermissionError, match="append-only"):
        verify_corpus_extension(expanded, continuation | {"tokenizer_sha256": {"reference": "other"}},
                                dataset, alignment, "pilot", 2)
