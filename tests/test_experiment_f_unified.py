"""Contract and numerical checks for the default Experiment F objective."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aspd.multimodel.llama_four.auxk_probe import probe
from aspd.multimodel.llama_four.firing import aggregate_firings, unpack_counts
from aspd.multimodel.llama_four.gpu_evidence import validate_auxk, validate_gpu
from aspd.multimodel.llama_four.metrics import owner_metrics
from aspd.multimodel.llama_four.plan import dry_plan
from aspd.multimodel.llama_four.resources import resource_estimate
from aspd.multimodel.llama_four.run import require_terminal_dense, validate_restored_state
from aspd.multimodel.llama_four.settings import PARTITIONED, UNIFIED, Settings, fingerprint
from aspd.multimodel.llama_four.storage import combined_preflight_plan, retention_peak
from aspd.multimodel.llama_four.trainer import firing_health, unified_batch_topk
from aspd.multimodel.v3.reconstruction import ActivationDecoder
from tests.test_experiment_f_remediation import ID, gpu_fixture

ROOT = Path("configs/llama_four_aspd")
CONFIG = ROOT / "experiment_f/main100m.json"
LEGACY = ROOT / "legacy_partitioned/main100m.json"


def test_config_diff_and_resource_identity():
    new, old = (Settings.read(path) for path in (CONFIG, LEGACY))
    assert new.variant == UNIFIED and old.variant == PARTITIONED
    fields = ("objective_variant", "shared_k", "delta_k", "top_k")
    assert {k: v for k, v in new.resolved().items() if k not in fields} == {
        k: v for k, v in old.resolved().items() if k not in fields
    }
    assert new.components == 8192 and new.top_k == 32
    assert new.warmup_updates * new.batch == 1_048_576
    assert new.sparse_updates * new.batch == 100_007_936
    new_sizing, legacy_sizing = map(resource_estimate, (new, old))
    assert new_sizing["parameters"] == legacy_sizing["parameters"]
    assert new_sizing["bytes"]["target_reference_selected_weights_per_rank"] == 0
    old_bytes = legacy_sizing["bytes"]
    assert old_bytes["target_reference_selected_weights_per_rank"] == 3_489_660_928
    assert retention_peak(new_sizing["bytes"], 2) == retention_peak(old_bytes, 2)
    reduced = Settings.read(ROOT / "reduced_gpu_smoke.json")
    assert (
        combined_preflight_plan(resource_estimate(reduced)["bytes"], reserve=reduced.reserve_bytes)[
            "combined_additional_peak_bytes"
        ]
        > old_bytes["stage_a_payload"]
    )


@pytest.mark.parametrize("fault", ["missing", "unknown", "dual_k", "missing_top_k"])
def test_unknown_or_implicit_experiment_variant_fails_closed(tmp_path, fault):
    values = json.loads(CONFIG.read_text())
    if fault == "missing":
        values.pop("objective_variant")
    elif fault == "unknown":
        values["objective_variant"] = "synthetic"
    elif fault == "dual_k":
        values["shared_k"] = 24
    else:
        values.pop("top_k")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="variant|top_k"):
        Settings.read(path)


def test_batch_topk_global_ties_invalid_anchors_and_empty_support():
    scores = torch.tensor([[[8.0, 0.0, 0.0, 7.0], [99.0, 99.0, 99.0, 99.0], [0.0, 7.0, 7.0, 6.0]]])
    mask = torch.tensor([[True, False, True]])
    selected = unified_batch_topk(scores, mask, 1)
    assert selected.nonzero().tolist() == [[0, 0, 0], [0, 0, 3]]
    assert selected.sum(dim=-1).tolist() == [[2, 0, 0]]
    assert selected.dtype == torch.bool and not selected.requires_grad
    # Move the highest scores to what used to be the Delta index, with no quota.
    highest = torch.tensor([[[0.0, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 4.0]]])
    assert unified_batch_topk(highest, torch.ones(1, 2, dtype=torch.bool), 1)[0, :, 3].all()
    assert not unified_batch_topk(scores, torch.zeros_like(mask), 1).any()
    assert not unified_batch_topk(torch.zeros_like(scores), mask, 1).any()
    one = torch.zeros_like(scores)
    one[0, 2, 3] = 1
    assert unified_batch_topk(one, mask, 3).sum() == 1


def test_unified_firing_and_auxk_have_no_index_categories():
    selected = torch.tensor([[[False, True, True, False], [False, False, False, True]]])
    record = firing_health(selected, torch.tensor([True, False, False, False]), None, (2,))
    result = aggregate_firings([record, record])
    assert set(result) == {"all", "anchors", "pools"}
    assert unpack_counts(record) == (0, 1, 1, 1)
    assert result["all"]["selected_slots"] == 8
    assert result["all"]["positive_support"] == 6
    assert result["all"]["training_dead_feature_fraction_at_last_pool"] == 0.25
    assert result["all"]["global"]["effective_dictionary_size"] == pytest.approx(3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        decoder = ActivationDecoder(16, 8)
    before = decoder.weight.detach().clone()
    evidence = probe(decoder, 4, 4, unified=True)
    validate_auxk(evidence, 16, 4, unified=True)
    assert torch.equal(decoder.weight, before) and decoder.weight.grad is None
    assert evidence["large"]["highest_index_positive"] > 0


def test_full_dictionary_metrics_pooled_macro_and_undefined():
    rows = [
        {
            "full_dictionary_delta/L12.q": dict(
                error=4.0, native_energy=2.0, prediction_energy=3.0, dot=1.0
            ),
            "full_dictionary_delta/L12.o": dict(
                error=1.0, native_energy=0.0, prediction_energy=1.0, dot=0.0
            ),
            "full_dictionary_delta/L13.down": dict(
                error=1.0, native_energy=8.0, prediction_energy=9.0, dot=8.0
            ),
        }
    ]
    m = owner_metrics(rows, "medical")
    assert "delta_by_matrix" not in m
    assert m["full_dictionary_delta_by_matrix"]["L12.o"]["full_dictionary_delta_nse"] is None
    assert m["full_dictionary_delta_by_matrix"]["L12.o"]["cosine_similarity"] is None
    assert m["full_dictionary_delta"]["full_dictionary_delta_nse"] == 0.5
    assert m["full_dictionary_delta"]["macro_full_dictionary_delta_nse"] == 1.0625
    assert m["full_dictionary_delta"]["unresolved_matrices"] == 1
    assert m["full_dictionary_delta_by_bank"]["pre"]["full_dictionary_delta_nse"] == 2
    assert m["full_dictionary_delta_by_layer"]["L13"]["full_dictionary_delta_nse"] == 0.125


def test_unified_stage_admission_and_checkpoint_variant(tmp_path):
    config = Settings.read(CONFIG)
    stage = tmp_path / "step"
    stage.mkdir()
    receipt = dict(stage="A", update=128, stage_update=128, objective_variant=UNIFIED)
    (stage / "manifest.json").write_text(json.dumps(dict(step=128, experiment_metadata=receipt)))
    require_terminal_dense(tmp_path, {}, stage, config, calibrate=False)
    state = receipt | {"run_id": "example", "cursor": {"exposures": 128 * config.batch}}
    validate_restored_state(state, "A", config, "example")
    for incompatible in (state | {"objective_variant": PARTITIONED}, state | {"calibration": None}):
        with pytest.raises(ValueError, match="Checkpoint stage"):
            validate_restored_state(incompatible, "A", config, "example")


@pytest.mark.parametrize("kind", ["full", "reduced"])
def test_unified_receipt_rejects_legacy_and_validates_new_phases(kind):
    receipt = gpu_fixture(kind)
    config = Settings.read(CONFIG)
    common = dict(
        code=ID,
        source=ID,
        models=receipt["models"],
        weights=receipt["merged_weights_sha256"],
        margin=0.15,
    )
    with pytest.raises(ValueError, match="objectives|identity"):
        validate_gpu(receipt, config, kind, **common)

    qualifying = Settings.read(
        ROOT
        / (
            "experiment_f/full_capacity_qualification.json"
            if kind == "full"
            else "reduced_gpu_smoke.json"
        )
    )
    receipt["run_settings"] = json.loads(json.dumps(qualifying.resolved()))
    receipt["objective_variant"] = UNIFIED
    receipt["identity"]["config_fingerprint"] = fingerprint(
        {"settings": receipt["run_settings"], "model_manifest": ID}
    )
    for run in receipt["runs"]:
        for owner in run["owners"].values():
            for phase in ("internal_delta_gradient_probe", "delta_calibration"):
                owner["phases"].pop(phase)
            for row in owner["auxk"].values():
                row["highest_index_positive"] = row.pop("delta_positive")
                row["positive"] = row.pop("shared_positive") + row["highest_index_positive"]
    validate_gpu(receipt, config, kind, **common)
    phases = receipt["runs"][0]["owners"]["base"]["phases"]
    phases["delta_calibration"] = phases["validation"]
    with pytest.raises(ValueError, match="Unexpected Delta training phases"):
        validate_gpu(receipt, config, kind, **common)


def test_default_dry_plan_stage_transition_and_snapshots():
    options = dict(
        account="example",
        qos="gpu",
        cpu_partition="cpu",
        models="/mnt/model-fixture",
        run_root="/tmp/run-fixture",
        checkpoint="/tmp/run-fixture/snapshot",
        storage_root=["/mnt/project-fixture"],
        lustre_project_id=None,
        training_hours=10,
        corpus_hours=2,
        localization_hours=2,
        database_budget_bytes=2**30,
    )
    new, legacy = [
        dry_plan(SimpleNamespace(config=str(path), **options)) for path in (CONFIG, LEGACY)
    ]
    assert new["commands_only"] and new["objective_variant"] == UNIFIED
    commands = {row["name"]: row for row in new["plan"]}
    assert "calibrate" not in commands
    assert "calibrate" in {row["name"] for row in legacy["plan"]}
    assert list(commands).index("stage_a") + 1 == list(commands).index("sparse_1221")
    assert [key for key, row in commands.items() if "--snapshot" in row["execution"]] == [
        "sparse_3052",
        "sparse_12208",
    ]


def test_unified_activation_finite_difference_at_fixed_selection():
    from aspd.multimodel.v3.objective import full_activation_fvu
    from aspd.multimodel.v3.sparse_support import prepare_sparse_support

    dtype = torch.float64
    scores = torch.tensor(
        [[[3.0, 2.0, 0.0, 1.0], [0.5, 0.0, 0.1, 0.2]]], dtype=dtype, requires_grad=True
    )
    valid = torch.ones(1, 2, dtype=torch.bool)
    selected = unified_batch_topk(scores, valid, 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        decoder = ActivationDecoder(4, 2).double()
    truth = torch.tensor([[[0.6, 0.8], [-1.0, 0.0]]], dtype=dtype)
    code = scores * selected
    sparse = prepare_sparse_support(code, valid, binary=True)
    value, _ = full_activation_fvu(
        code, decoder, truth, valid, support=sparse, sparse_backend="dense"
    )
    (direct,) = torch.autograd.grad(value, scores)

    def reference(q):
        prediction = torch.einsum("bac,dc->bad", q * selected, decoder.weight) + decoder.bias
        return (prediction - truth).square().sum() / (
            truth - truth.mean(dim=1, keepdim=True)
        ).square().sum()

    torch.testing.assert_close(value.double(), reference(scores), rtol=1e-6, atol=1e-7)
    diff = torch.empty_like(scores)
    step = 1e-5
    for index in range(scores.numel()):
        displacement = torch.zeros_like(scores)
        displacement.flatten()[index] = step
        diff.flatten()[index] = (
            reference(scores.detach() + displacement) - reference(scores.detach() - displacement)
        ) / (2 * step)
    error = (diff - direct).detach().abs().max().item()
    assert error < 5e-7
    assert not direct[~selected].any()
    print(f"unified_activation_max_finite_difference_error={error:.3e}")
