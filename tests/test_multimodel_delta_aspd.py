from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from aspd.multimodel.components import RankOneComponents
from aspd.multimodel.v3.delta_aspd import (
    Partition,
    calibrated_coefficient,
    delta_loss,
    joint_delta,
    partition_error_sums,
    reconstruction_metrics,
    restrict_support,
    select_partition,
)
from aspd.multimodel.v3.delta_aspd_training import DeltaTraining, load_design, storage_projection
from aspd.multimodel.v3.experiment_d import ExperimentD
from aspd.multimodel.v3.gating import V3BatchTopK
from aspd.multimodel.v3.sparse_support import prepare_sparse_support

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs/multimodel/aspd_v3"


def test_partition_frozen_and_stratified():
    firings = [i // 8 for i in range(128)]
    mass = [(i * 7) % 5 for i in range(128)]
    indices = select_partition(firings, mass)
    partition = Partition.from_indices(indices, 128, "cpu")
    assert len(indices) == 32
    assert partition.shared.numel() == 96
    assert torch.equal(torch.cat((partition.shared, partition.delta)).sort().values, torch.arange(128))
    assert all(len([i for i in indices if i // 8 == group]) == 2 for group in range(16))
    with pytest.raises(ValueError, match="unique"):
        Partition.from_indices((0, 0), 8, "cpu")


def test_da2_exact_global_gate_parity_and_checkpoint_state():
    scores = torch.arange(1, 193, dtype=torch.float32).reshape(1, 3, 64)
    valid = torch.ones(1, 3, dtype=torch.bool)
    partition = Partition.from_indices(tuple(range(0, 64, 4)), 64, "cpu")
    clean = V3BatchTopK(64, 32, pool_anchors=2)
    partitioned = V3BatchTopK(64, 32, pool_anchors=2)
    partitioned.install_partition(partition, dual=False)
    torch.testing.assert_close(clean(scores, valid).values, partitioned(scores, valid).values, atol=0, rtol=0)
    assert set(clean.state_dict()) == set(partitioned.state_dict())
    for key in clean.state_dict():
        torch.testing.assert_close(clean.state_dict()[key], partitioned.state_dict()[key], atol=0, rtol=0)

    training = object.__new__(DeltaTraining)
    training.owner = SimpleNamespace(gates={"pre": partitioned, "mid": partitioned})
    training.identity = {"arm": "DA2"}
    training.partitions = {"pre": partition, "mid": partition}
    state = training.checkpoint_state()
    partitioned.partition_thresholds.zero_()
    training.restore(state)
    assert training.checkpoint_state() == state
    with pytest.raises(ValueError, match="identity"):
        training.restore(state | {"identity": {"arm": "DA3"}})


def test_dual_k_independent_pools_padding_and_positive_underrun():
    partition = Partition.from_indices(tuple(range(0, 64, 4)), 64, "cpu")
    scores = torch.arange(1, 257, dtype=torch.float32).reshape(1, 4, 64)
    scores[..., partition.delta] = 0
    scores[0, 0, partition.delta[0]] = 1
    scores[0, 3, partition.delta] = 12
    valid = torch.tensor([[True, True, False, True]])
    gate = V3BatchTopK(64, 32, pool_anchors=2)
    gate.install_partition(partition, dual=True)
    scores.requires_grad_()
    code = gate(scores, valid)
    assert code.gate[0, :2, partition.shared].sum() == 48
    assert code.gate[0, :2, partition.delta].sum() == 1
    assert code.gate[0, 3, partition.shared].sum() == 24
    assert code.gate[0, 3, partition.delta].sum() == 8
    assert not code.gate[0, 2].any()
    assert int(gate.accepted_anchor_count) == 3
    assert gate.partition_thresholds[0] > gate.partition_thresholds[1] > 0
    code.values.sum().backward()
    assert torch.equal(scores.grad > 0, code.gate | ((scores == 0) & (scores.grad > 0)))


def _two_rank_reference(rank, rendezvous, restricted):
    torch.set_num_threads(1)
    from tests.loopback_f import backend
    dist.init_process_group(backend(), rank=rank, world_size=2, init_method=rendezvous)
    try:
        torch.manual_seed(1787)
        owners = [RankOneComponents(8, 3, 4), RankOneComponents(8, 3, 4)]
        native = torch.randn(2, 4, 3)
        x = torch.randn(1, 4, 3)
        valid = torch.tensor([[True, True, False, True]])
        codes = torch.rand(1, 4, 8, requires_grad=True)
        support = prepare_sparse_support(codes.detach(), valid, binary=True)
        active = torch.arange(8) >= 6
        selection = torch.ones(8, dtype=torch.bool)
        if restricted:
            selection = active
        support = restrict_support(support, selection)
        local = owners[rank].forward_sparse(
            x, support.position, support.feature, support.coefficient, compute_dtype=torch.float32,
        )
        result = joint_delta(local, rank)
        target = torch.nn.functional.linear(x, native[1] - native[0])
        energy = float(target[valid].square().sum(dim=-1).mean())
        loss = delta_loss(result, target, valid, energy)
        loss.backward()
        observed = [owners[rank].U.grad.clone(), owners[rank].V.grad.clone()]

        def dense_reference(component):
            reads = x.double() @ component.V.double().T
            return (reads * ((codes.detach() > 0) & selection)) @ component.U.double()

        owners[rank].zero_grad(set_to_none=True)
        reference = dense_reference(owners[1]) - dense_reference(owners[0])
        expected_loss = (reference[valid] - target[valid].double()).square().sum(-1).mean() / (energy + 1e-12)
        expected_loss.backward()
        torch.testing.assert_close(loss.double(), expected_loss, atol=5e-7, rtol=1e-6)
        torch.testing.assert_close(result[valid].double(), reference[valid], atol=5e-7, rtol=1e-6)
        for gradient, expected in zip(observed, (owners[rank].U.grad, owners[rank].V.grad), strict=True):
            torch.testing.assert_close(gradient, expected, atol=5e-7, rtol=1e-6)
            if restricted:
                assert int(torch.count_nonzero(gradient[~active])) == 0
        assert codes.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("restricted", [True, False])
def test_distributed_parameter_delta_matches_fp64_operator_and_gradients(tmp_path, restricted):
    mp.spawn(_two_rank_reference, args=((tmp_path/"delta-rdzv").as_uri(), restricted), nprocs=2, join=True)


def test_delta_energy_and_cancellation():
    native = torch.tensor([1.0, -1.0])
    shared = native * 2
    delta = -native
    results = partition_error_sums(native, shared, delta)
    assert reconstruction_metrics(results["full"]) == {"r_delta": 0, "cosine": 1, "norm_ratio": 1}
    assert reconstruction_metrics(results["delta"])["r_delta"] == 4
    assert results["shared_delta_cross_term"] == -8
    assert reconstruction_metrics(partition_error_sums(native, native * 0, native * 0)["full"])["r_delta"] == 1
    assert calibrated_coefficient(4.0, 16.0) == 0.05
    with pytest.raises(ValueError, match="unresolved"):
        delta_loss(native, native, torch.tensor(True), 0)


def test_design_and_storage_preserve_the_original_checkpoint():
    reference = CONFIG_DIR / "experiment_d_gemma_meditron.yaml"
    load_design(CONFIG_DIR / "experiment_d_delta_aspd.yaml", reference)
    spec = ExperimentD(reference)
    common = {"used": 1_452_636_979_200, "free": 403_875_651_584, "steps": 2442}
    one = storage_projection(spec, **common, remaining_arms=1)
    four = storage_projection(spec, **common, remaining_arms=4)
    assert not one["ready"] and not four["ready"]
    assert four["additional_bytes"] > one["additional_bytes"] + 3 * one["checkpoint_slot_bytes"]
    assert one["project_deficit_bytes"] > 0 and one["filesystem_reserve_deficit_bytes"] > 0


def test_da0_has_no_delta_allocation_or_partition():
    bridge = SimpleNamespace(identity={"lambda_delta": 0.0, "delta_indices": None},
                             calibration={"energies": {}}, arm="DA0")
    runtime = DeltaTraining(None, None, bridge, "cpu")
    assert runtime.operators is runtime.partitions is None
    assert runtime.backward(None, None, None, 0.25) == 0


def test_parameter_transfer_preserves_native_remainder_and_reverses():
    from aspd.multimodel.v3.delta_aspd_evaluation import apply_parameter_transfer

    x = torch.tensor([[2.0, 3.0], [4.0, 1.0]])
    u_g, v_g = torch.tensor([[1.0, 3.0]]), torch.tensor([[2.0, 1.0]])
    u_m, v_m = torch.tensor([[5.0, 2.0]]), torch.tensor([[1.0, 4.0]])
    gate = torch.tensor([[True], [False]])
    clean = torch.full((2, 2), 10.0)
    result = apply_parameter_transfer(clean, x, u_g, v_g, u_m, v_m, gate, direction=1)
    expected = clean + x @ (u_m.T @ v_m - u_g.T @ v_g).T * gate
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    restored = apply_parameter_transfer(result, x, u_g, v_g, u_m, v_m, gate, direction=-1)
    torch.testing.assert_close(restored, clean, atol=0, rtol=0)


def test_admission_rejects_missing_authorization(tmp_path):
    from aspd.multimodel.v3.delta_aspd_training import DeltaBridge

    args = SimpleNamespace(
        delta_aspd_design=CONFIG_DIR / "experiment_d_delta_aspd.yaml",
        delta_aspd_arm="DA1", mode="pilot", max_steps=2442, strategy="model_owned",
        skip_checkpoint=False, experiment_c_authorization=None, experiment_c_evidence=None,
        run_dir=tmp_path / "job_DA1_test",
    )
    with pytest.raises(PermissionError, match="explicitly scoped"):
        DeltaBridge(CONFIG_DIR / "experiment_d_gemma_meditron.yaml", args, "a" * 40)


def test_grouped_evaluation_sums_energy_and_absolute_error_by_document():
    from aspd.multimodel.v3.delta_aspd_evaluation import grouped_error_sums

    gold = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]])
    predicted = gold.clone()
    predicted[:, 1] = 0
    observed = grouped_error_sums(gold, predicted, torch.tensor([0, 1, 0]), 2)
    assert observed[0] == {"native_squared_norm": 66., "reconstructed_squared_norm": 66.,
                           "error_squared_norm": 0., "inner_product": 66.}
    assert observed[1] == {"native_squared_norm": 25., "reconstructed_squared_norm": 0.,
                           "error_squared_norm": 25., "inner_product": 0.}
