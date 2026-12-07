from pathlib import Path

import pytest
import torch

from aspd.multimodel.v3.layer_masking import (
    LayerMaskingRun,
    mask_encoder_inputs,
    require_layer_masking_evaluation_protocol,
    sample_layer_keep,
)
from aspd.multimodel.v3.model_owned_checkpoint import ModelOwnedCheckpoint


def test_mask_rng_isolated_replay_and_frequency():
    before = torch.random.get_rng_state().clone()
    coordinates = dict(seed=0, completed_steps=1221, pool_index=2, anchor_shape=(1, 2048))
    assert sample_layer_keep(0, model_rank=0, **coordinates) is None
    rank_masks = [sample_layer_keep(0.05, model_rank=rank, **coordinates) for rank in range(3)]
    replay = sample_layer_keep(0.05, model_rank=1, **coordinates)
    next_mask = sample_layer_keep(0.05, model_rank=1, **{**coordinates, "pool_index": 3})
    assert torch.equal(rank_masks[1], replay)
    assert not torch.equal(rank_masks[1], next_mask)
    assert not torch.equal(rank_masks[0], rank_masks[1])
    assert torch.equal(before, torch.random.get_rng_state())
    assert 0.04 < (~torch.stack(rank_masks)).float().mean() < 0.06


def test_mask_only_intended_tensor_rows_without_scaling_or_mutation():
    layers = tuple(torch.full((1, 3, 2), layer + 1.0) for layer in range(8))
    clean_before = tuple(value.clone() for value in layers)
    keep = torch.ones((1, 3, 8), dtype=torch.bool)
    keep[0, :, 1] = False
    keep[0, 0, 5] = False
    masked = mask_encoder_inputs(layers, keep, torch.tensor([[True, True, False]]))
    torch.testing.assert_close(masked[1], torch.tensor([[[0.0, 0.0], [0.0, 0.0], [2.0, 2.0]]]))
    torch.testing.assert_close(masked[5], torch.tensor([[[0.0, 0.0], [6.0, 6.0], [6.0, 6.0]]]))
    assert torch.equal(masked[4], layers[4])
    for actual, expected in zip(layers, clean_before, strict=True):
        assert torch.equal(actual, expected)


def test_checkpoint_retention_protects_exact_resume_milestones(tmp_path, monkeypatch):
    manager = ModelOwnedCheckpoint(tmp_path, protected_steps=(1221, 3052))
    for step in (1221, 2000, 3000, 3052, 4000, 5000):
        directory = tmp_path / f"step-{step:09d}"
        directory.mkdir()
        (directory / "COMPLETE").touch()
    monkeypatch.setattr(manager, "_rank_world", lambda: (0, 3))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)

    before = [int(path.name[5:]) for path in manager.prune_before_atomic_replacement()]
    assert before == [2000, 3000, 4000]
    assert [int(path.name[5:]) for path in manager.complete_checkpoints()] == [1221, 3052, 5000]

    directory = tmp_path / "step-000006000"
    directory.mkdir()
    (directory / "COMPLETE").touch()
    assert manager.prune_after_verified_replacement() == []
    assert len(manager.complete_checkpoints()) == 4


def test_storage_admission_accounts_for_both_arms_and_atomic_writes(tmp_path: Path):
    run = LayerMaskingRun("b" * 64, "a" * 64, "B0", tmp_path, (tmp_path,), 10**12, 127_261_532_160)
    main = run.storage_projection("main", 0)
    assert main["status"] == "STORAGE_BLOCKED"
    assert main["checkpoint_slots"] >= 8
    assert run.storage_projection("preflight", 953_879_000_000)["status"] == "STORAGE_BLOCKED"
    assert run.storage_projection("preflight", 0)["status"] == "PASS"


def test_unfrozen_evaluation_protocol_refuses_heldout():
    with pytest.raises(ValueError, match="not frozen"):
        require_layer_masking_evaluation_protocol({"status": "DRAFT"})


def test_compact_stage_deltas_and_independent_stage_precision():
    from aspd.multimodel.discovery.layer_coherence import Readouts
    from aspd.multimodel.discovery.layer_coherence_anchor import (
        clean_active_changes,
        stage_precision,
    )

    clean_raw = torch.tensor([[[1.0, 3.0], [1.0, 3.0]]])
    norm = torch.tensor([[[1.0, 2.0], [1.0, 2.0]]])
    clean_code = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
    clean = Readouts(clean_raw, norm, norm, clean_code)
    edited = Readouts(clean_raw + 2, norm - 1, norm - 1, torch.tensor([[[0.0, 1.0], [0.0, 3.0]]]))
    coords = clean.support.nonzero(as_tuple=True)
    result = clean_active_changes(
        clean, edited, coords, normalization_epsilon=0, relative_epsilon=1e-8
    )
    torch.testing.assert_close(
        result, torch.tensor([[2.0, 2.0], [-1.0, -1.0], [2.0, 2.0], [-1.0, 0.5], [-1.0, 0.0]])
    )
    wide = result.clone()
    wide[0] = 0
    report = stage_precision(result, wide, torch.zeros_like(result), torch.tensor([True, False]))
    assert report["raw"]["fraction_gt_10x_gap"] == 0
    assert report["normalized"]["fraction_gt_10x_gap"] == 1
    assert report["relative_code"]["eligible_clean_entries"] == 1
    assert report["binary"]["fraction_gt_10x_gap"] == 0.5


def test_production_admission_rejects_mismatched_preflight_anchor_order():
    from copy import deepcopy

    from aspd.multimodel.v3.layer_masking import (
        ALIGNMENT_MANIFEST_SHA256,
        BASE_CONFIG_SHA256,
        DATASET_MANIFEST_SHA256,
        RNG_DOMAIN,
        validate_paired_preflights,
    )

    def report(arm, probability):
        return {
            "status": "PASS",
            "mode": "preflight",
            "world_size": 3,
            "logical_target_count": 168,
            "optimizer_steps": 4,
            "git_sha": "source",
            "config_file_sha256": BASE_CONFIG_SHA256,
            "dataset_manifest_sha256": DATASET_MANIFEST_SHA256,
            "alignment_manifest_sha256": ALIGNMENT_MANIFEST_SHA256,
            "uninterrupted_vs_resumed_next_update": "BITWISE_EXACT",
            "dcp_save_reload_resume_update": "PASS",
            "checkpoint_parameter_and_adam_restore_probe": "PASS",
            "checkpoint_bytes": 1024,
            "layer_masking_support_agreement": "PASS",
            "initial_common_state_by_rank": ["shared-init"],
            "layer_masking_preflight_anchor_digests": ["a", "b", "c", "d"],
            "layer_masking_by_rank": [
                [
                    {"model": model, "masked": round(65536 * probability), "eligible": 65536}
                    for model in ("gemma", "smol", "granite")
                ]
                for _ in range(4)
            ],
            "stochastic_layer_masking": {
                "experiment": RNG_DOMAIN,
                "arm": arm,
                "probability": probability,
                "contract_sha256": "config",
            },
        }

    control, mask = report("B0", 0.0), report("B1", 0.05)
    validate_paired_preflights(control, mask, git_sha="source", contract_sha256="config")
    mismatched = deepcopy(mask)
    mismatched["layer_masking_preflight_anchor_digests"].reverse()
    with pytest.raises(ValueError, match="anchor_digests"):
        validate_paired_preflights(control, mismatched, git_sha="source", contract_sha256="config")
    mismatched = deepcopy(mask)
    mismatched["layer_masking_by_rank"][0][0]["masked"] = 0
    with pytest.raises(ValueError, match="mask frequency"):
        validate_paired_preflights(control, mismatched, git_sha="source", contract_sha256="config")


def test_preflight_exception_counts_only_pending_checkpoint_writes(tmp_path):
    import json
    from dataclasses import replace

    from aspd.multimodel.v3.layer_masking import file_sha

    initial_bytes = 798_593_073_152
    baseline = LayerMaskingRun(
        "b" * 64,
        "a" * 64,
        "B0",
        tmp_path,
        (tmp_path,),
        1_000_000_000_000,
        138_879_325_405,
        1_100_000_000_000,
    )
    first = baseline.storage_projection("preflight", initial_bytes)
    assert first["status"] == "PASS"
    assert first["checkpoint_slots"] == 2
    assert first["ceiling_bytes"] == 1_100_000_000_000
    assert baseline.storage_projection("main", initial_bytes)["ceiling_bytes"] == 1_000_000_000_000

    treatment = replace(baseline, arm="B1")
    with_baseline = initial_bytes + 127_271_274_517
    assert treatment.storage_projection("preflight", with_baseline)["status"] == "STORAGE_BLOCKED"

    root = baseline.run_dir("preflight")
    checkpoint = root / "checkpoints" / "step-000000003"
    checkpoint.mkdir(parents=True)
    manifest = checkpoint / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "step": 3,
                "world_size": 3,
                "experiment_metadata": {"stochastic_layer_masking": baseline.metadata()},
            }
        )
    )
    (checkpoint / "COMPLETE").write_text(json.dumps({"manifest_sha256": file_sha(manifest)}))
    (root / "preflight_report.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "optimizer_steps": 4,
                "checkpoint_path": str(checkpoint),
                "uninterrupted_vs_resumed_next_update": "BITWISE_EXACT",
                "stochastic_layer_masking": baseline.metadata(),
            }
        )
    )
    second = treatment.storage_projection("preflight", with_baseline)
    assert second["checkpoint_slots"] == 1
    assert second["status"] == "PASS"
    manifest.write_text('{"status":"tampered"}')
    assert treatment.storage_projection("preflight", with_baseline)["status"] == "STORAGE_BLOCKED"
