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


@pytest.mark.parametrize("fault", (
    None, "delta_receipt", "stale", "wrong_pool", "wrong_mask", "missing_owner",
    "inactive_mid", "gradient_error", "memory_regression",
))
def test_active_auxk_canary_qualifies_both_owners_and_banks(fault):
    from aspd.multimodel.v3.experiment_e_training import (
        AUXK_CANARY_SCOPE,
        verify_auxk_canary,
    )

    calibration = {
        "scope": "gemma4_frozen_calibration_no_optimizer", "status": "PASS",
        "config_fingerprint": "config", "population_sha256": "population",
        "pools": [{"ordered_anchors_sha256": "first-pool"}],
    }
    receipt = {
        "status": "PASS", "scope": AUXK_CANARY_SCOPE, "split": "validation", "arm": "DA3",
        "git_sha": "trainer", "config_fingerprint": "config", "calibration_sha256": "delta-file",
        "optimizer_steps": 4, "optimizer_updates_in_canary": 0, "unique_validation_anchors": 2048,
        "population_sha256": "population", "ordered_anchors_sha256": "first-pool",
        "models": [{
            "model": role, "passes": True, "dead_features": {"pre": 2719, "mid": 2719},
            "backends": {
                backend: {
                    "losses": {"auxk": 1.0, f"loss/auxk/pre/{role}/window_0": 0.5,
                               f"loss/auxk/mid/{role}/window_0": 0.5},
                    "peak_allocated_bytes_without_adam": peak,
                }
                for backend, peak in (("indexed", 20), ("dense_fp32", 10))
            },
            "loss_relative_errors": dict.fromkeys(("activation", "auxk", "internal", "total"), 1e-7),
            "parameter_gradient_relative_errors": {
                "activation_banks.pre.weight": 1e-7, "shared_encoders.pre.weight": 1e-7,
                "local_encoders.pre.weight": 1e-7,
            },
        } for role in ("reference", "target")],
    }
    first = receipt["models"][0]
    if fault == "delta_receipt":
        receipt = calibration
    elif fault == "stale":
        receipt["git_sha"] = "other-trainer"
    elif fault == "wrong_pool":
        receipt["ordered_anchors_sha256"] = "second-pool"
    elif fault == "wrong_mask":
        first["dead_features"]["mid"] -= 1
    elif fault == "missing_owner":
        receipt["models"].pop()
    elif fault == "inactive_mid":
        first["backends"]["dense_fp32"]["losses"]["loss/auxk/mid/reference/window_0"] = 0.0
    elif fault == "gradient_error":
        first["parameter_gradient_relative_errors"]["activation_banks.pre.weight"] = 0.01
    elif fault == "memory_regression":
        first["backends"]["dense_fp32"]["peak_allocated_bytes_without_adam"] = 25
    if fault is None:
        verify_auxk_canary(receipt, calibration, "delta-file", "trainer")
        with pytest.raises(PermissionError, match="AuxK"):
            verify_auxk_canary(receipt, calibration, "delta-file", "trainer", arm="DA0")
        receipt["arm"] = "DA0"
        with pytest.raises(PermissionError, match="isolated PRE/MID"):
            verify_auxk_canary(receipt, calibration, "delta-file", "trainer", arm="DA0")
        receipt.update(auxk_memory_scope="first_decoder_per_bank", indexed_auxk_rows_per_chunk=128)
        for model in receipt["models"]:
            indexed, dense = (model["backends"][name] for name in ("indexed", "dense_fp32"))
            dense["peak_allocated_bytes_without_adam"] = indexed["peak_allocated_bytes_without_adam"]
            indexed["auxk_peak_extra_bytes_by_bank"] = {"pre": 9, "mid": 8}
            dense["auxk_peak_extra_bytes_by_bank"] = {"pre": 4, "mid": 3}
        verify_auxk_canary(receipt, calibration, "delta-file", "trainer", arm="DA0")
        first["backends"]["dense_fp32"]["peak_allocated_bytes_without_adam"] += 1
        with pytest.raises(PermissionError, match="AuxK canary"):
            verify_auxk_canary(receipt, calibration, "delta-file", "trainer", arm="DA0")
        first["backends"]["dense_fp32"]["peak_allocated_bytes_without_adam"] -= 1
        first["backends"]["dense_fp32"]["auxk_peak_extra_bytes_by_bank"]["pre"] = 9
        with pytest.raises(PermissionError, match="AuxK canary"):
            verify_auxk_canary(receipt, calibration, "delta-file", "trainer", arm="DA0")
    else:
        with pytest.raises(PermissionError, match="AuxK"):
            verify_auxk_canary(receipt, calibration, "delta-file", "trainer")


def test_pilot_requires_auxk_from_its_actual_preflight_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from aspd.multimodel.v3 import experiment_d, experiment_e_training
    from aspd.multimodel.v3.experiment_e_training import ExperimentEBridge

    checkpoint = tmp_path / "preflight"
    monkeypatch.setattr(experiment_e_training, "OUTPUT", tmp_path)
    monkeypatch.setattr(experiment_d, "verified_checkpoint", lambda *args, **kwargs: (checkpoint, "checkpoint"))
    bridge = ExperimentEBridge.__new__(ExperimentEBridge)
    bridge.spec = SimpleNamespace(settings={"stages": {"required_pilot_steps": 1221}})
    bridge.config = SimpleNamespace(fingerprint=lambda: "config")
    bridge.identity = {"arm": "DA3"}
    bridge.predecessor_dataset_sha256 = "dataset"
    args = SimpleNamespace(mode="pilot", resume_checkpoint=checkpoint)
    refs = {"alignment": SimpleNamespace(sha256="alignment")}
    receipt = {
        "predecessor": {
            "status": "PASS", "optimizer_steps": 4, "mode": "preflight", "git_sha": "trainer",
            "delta_aspd": bridge.identity, "dataset_manifest_sha256": "dataset",
            "alignment_manifest_sha256": "alignment", "checkpoint_parameter_and_adam_restore_probe": "PASS",
            "dcp_save_reload_resume_update": "PASS", "uninterrupted_vs_resumed_next_update": "BITWISE_EXACT",
        },
        "auxk_canary": {
            "checkpoint_manifest_sha256": "checkpoint", "dataset_manifest_sha256": "dataset",
            "alignment_manifest_sha256": "alignment",
        },
    }
    bridge._verify_previous(args, "trainer", refs, receipt)
    assert bridge.predecessor == (checkpoint, "checkpoint")
    receipt["auxk_canary"]["checkpoint_manifest_sha256"] = "other"
    with pytest.raises(PermissionError, match="actual pilot predecessor"):
        bridge._verify_previous(args, "trainer", refs, receipt)


def test_bounded_compressed_writer_round_trips_and_enforces_budget(tmp_path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.api import CheckpointException

    from aspd.multimodel.v3.model_owned_checkpoint import _model_owned_writer

    model = torch.arange(16384, dtype=torch.float32).reshape(128, 128)
    state = {"model": model, "adam": {"exp_avg": torch.zeros_like(model), "exp_avg_sq": model.square()}}
    path = tmp_path / "complete"
    dcp.save(state, storage_writer=_model_owned_writer(path, 1_000_000), no_dist=True)
    restored = {"model": torch.zeros_like(model),
                "adam": {name: torch.zeros_like(value) for name, value in state["adam"].items()}}
    dcp.load(restored, checkpoint_id=path, no_dist=True)
    assert torch.equal(restored["model"], model)
    assert all(torch.equal(restored["adam"][name], value) for name, value in state["adam"].items())
    overflow = tmp_path / "incomplete"
    with pytest.raises(CheckpointException, match="write budget"):
        dcp.save(state, storage_writer=_model_owned_writer(overflow, 512), no_dist=True)
    assert sum(p.stat().st_size for p in overflow.iterdir()) <= 512
    assert not (overflow / ".metadata").exists()


def test_main_dispatch_requires_live_storage_and_binds_pilot(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from aspd.multimodel.cli import submit_gemma4_em_main as dispatch

    def write(path, record):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))

    state = {"ready": False}
    output = tmp_path / "training"
    assets = tmp_path / "assets"
    checkpoint = output / "job_2_pilot/checkpoints/step-000001221"
    json_ref = {"path": "original", "sha256": "abc"}
    pilot_admission = assets / "qualified-pilot-2"
    write(pilot_admission / "evidence.json", {"dataset": json_ref, "alignment": json_ref})
    write(pilot_admission / "contract.json", {
        "stage": "pilot", "git_sha": "main-commit",
        "evidence_sha256": dispatch.sha256(pilot_admission / "evidence.json"),
    })
    write(assets / "corpus-500m-1/dataset.json", {})
    write(assets / "corpus-500m-1/alignment.json", {})
    write(assets / "pilot-heldout-3.json", {})
    write(output / "job_2_pilot/benchmark_report.json", {
        "slurm_job_id": "2", "git_sha": "main-commit", "checkpoint_path": str(checkpoint), "optimizer_steps": 1221,
        "step_seconds_p95": 7, "checkpoint_seconds_save": 120,
    })
    monkeypatch.setattr(dispatch, "OUTPUT", output)

    def bridge(config, args, commit):
        assert config == dispatch.CONFIG
        assert args.resume_checkpoint == checkpoint
        assert commit == "main-commit"
        contract = json.loads(args.experiment_e_contract.read_bytes())
        evidence = json.loads(args.experiment_e_evidence.read_bytes())
        assert contract["evidence_sha256"] == dispatch.sha256(args.experiment_e_evidence)
        assert contract["optimizer_steps"] == 61036
        assert contract["stage"] == args.mode == "main"
        assert evidence["pilot_dataset"] == json_ref
        assert evidence["pilot_heldout"]["path"].endswith("pilot-heldout-3.json")
        stream = assets / "corpus-500m-1/dataset.json"
        return SimpleNamespace(
            general_ref=SimpleNamespace(path=stream, sha256=dispatch.sha256(stream)),
            coding_ref=SimpleNamespace(path=stream, sha256=dispatch.sha256(stream)),
            verify_initial_storage=lambda: state.copy(), steps=61036,
            spec=SimpleNamespace(runtime={"checkpoint_every_steps": 1221}),
        )

    monkeypatch.setattr(dispatch, "ExperimentEBridge", bridge)
    args = SimpleNamespace(
        assets=assets, corpus_job="1", pilot_job="2", heldout_job="3", commit="main-commit",
        pilot_admission=pilot_admission,
    )
    failed = tmp_path / "failed"
    failed.mkdir()
    with pytest.raises(PermissionError, match="storage admission"):
        dispatch.prepare(args, failed)
    assert not json.loads((failed / "storage.json").read_bytes())["ready"]
    state["ready"] = True
    admitted = tmp_path / "admitted"
    admitted.mkdir()
    command = dispatch.prepare(args, admitted)
    assert command[:3] == ["sbatch", "--parsable", f"--job-name={dispatch.JOB_NAME}"]
    assert command[-1] == str(checkpoint)
    write(pilot_admission / "evidence.json", {"dataset": json_ref, "alignment": {"sha256": "changed"}})
    with pytest.raises(ValueError, match="sealed admission"):
        dispatch.prepare(args, tmp_path / "mismatched")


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


def test_chunked_indexed_auxk_preserves_full_pool_loss_and_gradients():
    from aspd.multimodel.v3.objective import auxk_dead_feature_loss
    from aspd.multimodel.v3.reconstruction import ActivationDecoder

    rng = torch.Generator().manual_seed(16)
    decoder = ActivationDecoder(13, 7)
    with torch.no_grad():
        decoder.weight.copy_(torch.randn(7, 13, generator=rng))
    scores = torch.randn(1, 21, 13, generator=rng).relu().requires_grad_()
    target = torch.randn(1, 21, 7, generator=rng)
    full = torch.randn(1, 21, 7, generator=rng)
    valid = torch.arange(21).reshape(1, -1) % 3 != 0
    dead = torch.arange(13) % 4 != 0
    losses, gradients = [], []
    for chunk in (None, 4):
        loss = auxk_dead_feature_loss(
            scores, decoder, target, full, valid, dead,
            top_k_aux=7, indexed_rows_per_chunk=chunk,
        )
        losses.append(loss.detach())
        gradients.append(torch.autograd.grad(loss, (scores, decoder.weight)))
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for original, chunked in zip(*gradients, strict=True):
        torch.testing.assert_close(original, chunked, rtol=1e-6, atol=1e-7)


def test_da0_retry_can_only_reuse_pinned_verified_preflight():
    from aspd.multimodel.v3.experiment_e_training import (
        DA0_VERIFIED_PREFLIGHT_GIT,
        DA0_VERIFIED_PREFLIGHT_MANIFEST,
        matches_training_checkpoint,
    )

    report = {
        "git_sha": DA0_VERIFIED_PREFLIGHT_GIT, "mode": "preflight",
        "delta_aspd": {"arm": "DA0"},
    }
    assert matches_training_checkpoint(report, DA0_VERIFIED_PREFLIGHT_MANIFEST, "new-trainer")
    assert not matches_training_checkpoint(report, "other-manifest", "new-trainer")
    assert not matches_training_checkpoint(
        {**report, "delta_aspd": {"arm": "DA3"}}, DA0_VERIFIED_PREFLIGHT_MANIFEST, "new-trainer",
    )


def test_gate_replay_norm_control_preserves_coordinate_magnitudes():
    from aspd.multimodel.cli.diagnose_gemma4_gate_concentration import cross_fitted_offset

    calibration = torch.arange(1, 49, dtype=torch.float32).reshape(1, 12, 4)
    proposed = cross_fitted_offset(calibration, control=False, seed=91)
    control = cross_fitted_offset(calibration, control=True, seed=91)
    torch.testing.assert_close(proposed, calibration.mean(dim=(0, 1), keepdim=True))
    torch.testing.assert_close(control.abs(), proposed.abs(), rtol=0, atol=0)
    torch.testing.assert_close(
        control, cross_fitted_offset(calibration, control=True, seed=91), rtol=0, atol=0,
    )


def test_gate_replay_screen_rejects_reconstruction_tradeoff_and_control_tie():
    from aspd.multimodel.cli.diagnose_gemma4_gate_concentration import (
        BANKS,
        BOUNDARIES,
        OWNERS,
        screen_candidates,
    )

    rows = []
    for bank in BANKS:
        for pool in range(2):
            arms = {"clean": 100}
            for site in BOUNDARIES:
                arms[site] = 120
                arms[site + "_norm_control"] = 110
            for arm, size in arms.items():
                rows.append({
                    "arm": arm, "bank": bank, "pool": pool, "effective_dictionary_size": size,
                    "activation_mean_fvu": dict.fromkeys(OWNERS, 0.50),
                })
    assert all(site["screen_pass"] for site in screen_candidates(rows).values())
    next(row for row in rows if row["arm"] == "packer_input")["activation_mean_fvu"]["target"] = 0.56
    next(row for row in rows if row["arm"] == "raw_logits_norm_control")["effective_dictionary_size"] = 120
    result = screen_candidates(rows)
    assert not result["packer_input"]["screen_pass"]
    assert not result["raw_logits"]["screen_pass"]
    assert result["readout_input"]["screen_pass"]


def test_compensated_packer_preserves_forward_and_centers_weight_gradients():
    from aspd.multimodel.cli.diagnose_gemma4_gate_concentration import packer_gradient_norm
    from aspd.multimodel.v3.encoder import LearnedProjectionPacker

    packer = LearnedProjectionPacker(3, 2, 2, dtype=torch.float64)
    x = torch.tensor([[[2.0, 5.0, 10.0], [4.0, 7.0, 11.0]]], dtype=torch.float64)
    center = torch.tensor([3.0, 6.0, 10.5], dtype=torch.float64)
    upstream = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]], [[2.0, 3.0], [3.0, 5.0]]]], dtype=torch.float64)
    weight = packer.projection.weight.detach().clone()
    bias = packer.projection.bias.detach().clone()
    baseline = packer(x).detach()
    assert "input_center" not in packer.state_dict()

    packer.recenter_input_(center)
    torch.testing.assert_close(packer.projection.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(packer.projection.bias, bias, rtol=0, atol=0)
    torch.testing.assert_close(packer.input_center_reference, weight @ center)
    torch.testing.assert_close(packer(x), baseline, rtol=0, atol=0)
    original = x.clone()
    (packer(x) * upstream).sum().backward()
    expected_gradient = upstream.reshape(2, 4).T @ (x.reshape(2, 3) - center)
    torch.testing.assert_close(packer.projection.weight.grad, expected_gradient)
    torch.testing.assert_close(packer.projection.bias.grad, upstream.reshape(2, 4).sum(0))
    torch.testing.assert_close(packer_gradient_norm(upstream, x - center), expected_gradient.norm())
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert packer.input_center.grad is None

    torch.optim.SGD(packer.parameters(), lr=0.03).step()
    explicit_centered = (x - center) @ packer.projection.weight.T + packer.projection.bias + weight @ center
    torch.testing.assert_close(packer(x).reshape_as(explicit_centered), explicit_centered)
    restored = LearnedProjectionPacker(3, 2, 2, dtype=torch.float64)
    restored.recenter_input_(torch.zeros_like(center))
    restored.load_state_dict(packer.state_dict(), strict=True)
    torch.testing.assert_close(restored(x), packer(x), rtol=0, atol=0)
    with pytest.raises(ValueError, match="already configured"):
        restored.recenter_input_(center)


def test_compensated_packer_preserves_initial_bf16_autocast_path():
    from aspd.multimodel.v3.encoder import LearnedProjectionPacker

    packer = LearnedProjectionPacker(4, 2, 2, dtype=torch.float32)
    generator = torch.Generator().manual_seed(912)
    x = torch.randn(1, 12, 4, generator=generator) + 8
    mean = x[:, :6].mean((0, 1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        baseline = packer(x)
        assert baseline.dtype == torch.bfloat16
        packer.recenter_input_(mean)
        torch.testing.assert_close(packer(x), baseline, rtol=0, atol=0)


def test_centered_packer_admission_requires_sealed_full_pool_parity():
    from copy import deepcopy
    from types import SimpleNamespace

    from aspd.multimodel.v3.experiment_e_training import verified_packer_centers

    roles = ("reference", "target")
    spec = SimpleNamespace(
        config=SimpleNamespace(optimization=SimpleNamespace(seed=0), fingerprint=lambda: "config"),
        registry={role: SimpleNamespace(hidden_size=3, layers=(0, 1)) for role in roles},
    )
    calibration = {
        "population_sha256": "population",
        "pools": [
            {"ordered_anchors_sha256": "fit-pool", "documents": ["fit", "spilled"]},
            {"ordered_anchors_sha256": "parity-pool", "documents": ["parity", "spilled"]},
        ],
    }
    fit = {
        "ordered_anchors_sha256": "fit-pool", "fit_anchors": 1024,
        "fit_anchor_sha256": "b" * 64, "documents": ["fit"],
    }
    parity = {
        "ordered_anchors_sha256": "parity-pool", "evaluated_anchors": 2048,
        "documents": ["parity", "spilled"],
    }
    site_parity = {"raw_logits_equal": True, "sparse_values_equal": True, "support_flips": 0}
    parity["models"] = [{
        "owner": role, "passes": True, "centers": {"pre": [0.1] * 6, "mid": [0.2] * 6},
        "parity": {precision: {site: dict(site_parity) for site in ("pre", "mid")}
                   for precision in ("fp32", "bf16")},
    } for role in roles]
    evidence = {
        "status": "PASS", "scope": "gemma4_centered_packer_initialization_parity",
        "seed": 0, "optimizer_updates": 0, "population_sha256": "population",
        "calibration_sha256": "calibration", "config_fingerprint": "config", "pools": [fit, parity],
    }
    centers = verified_packer_centers(evidence, calibration, "calibration", spec)
    assert centers["reference"]["pre"] == [0.1] * 6
    failures = (
        ("scope", "frozen_dummy"),
        ("optimizer_updates", 1),
        ("status", "FAIL"),
        ("calibration_sha256", "different"),
    )
    for field, bad in failures:
        with pytest.raises(PermissionError):
            verified_packer_centers({**evidence, field: bad}, calibration, "calibration", spec)
    invalid = deepcopy(evidence)
    invalid["pools"][0]["documents"].append("spilled")
    with pytest.raises(PermissionError):
        verified_packer_centers(invalid, calibration, "calibration", spec)
    invalid = deepcopy(evidence)
    invalid["pools"][1]["models"][1]["parity"]["bf16"]["mid"]["support_flips"] = 1
    with pytest.raises(PermissionError):
        verified_packer_centers(invalid, calibration, "calibration", spec)


def test_centered_packer_canary_upcasts_native_bf16_only_for_fp32_reference():
    from types import SimpleNamespace

    from aspd.multimodel.cli.gemma4_em_delta_calibration import qualify_centered_packer
    from aspd.multimodel.v3.encoder import LearnedProjectionPacker
    from aspd.multimodel.v3.model_owned import LocalCaptureBatch

    class LocalOwner:
        local_model_key = "reference"

        def __init__(self):
            self.local_encoders = {
                site: SimpleNamespace(packer=LearnedProjectionPacker(4, 2, 2)) for site in ("pre", "mid")
            }
            self.input_dtypes = []

        def encode(self, capture, *, update_statistics):
            assert not update_statistics
            self.input_dtypes.append(capture.activations["pre"][0].dtype)
            self.latest_projection_logits = {
                site: local.packer(torch.cat(capture.activations[site], dim=-1))
                for site, local in self.local_encoders.items()
            }
            return None, {
                site: SimpleNamespace(values=logits.relu()) for site, logits in self.latest_projection_logits.items()
            }, None, None

    capture = LocalCaptureBatch(
        "reference", {site: [torch.ones(1, 3, 2, dtype=torch.bfloat16)] * 2 for site in ("pre", "mid")},
        {}, {}, torch.ones(1, 3, dtype=torch.bool),
    )
    owner = LocalOwner()
    result = qualify_centered_packer(owner, capture, dict.fromkeys(("pre", "mid"), torch.arange(4.0)))
    assert result["passes"]
    assert owner.input_dtypes == [torch.float32, torch.float32, torch.bfloat16, torch.bfloat16]
    assert capture.activations["pre"][0].dtype == torch.bfloat16
    assert all(local.packer.input_center is None for local in owner.local_encoders.values())
