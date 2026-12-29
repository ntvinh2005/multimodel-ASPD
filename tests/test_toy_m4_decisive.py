"""Check rank-one residual accounting and the fixed-coefficient selector."""

import torch

from experiments.toy_m4_decisive_v1.physics import (
    fixed_support_span,
    residual_parts,
    select_rank_one,
)


def test_physical_residual_telescope_keeps_bias_gate_and_context_separate():
    read = torch.tensor([[1.0, 2.0, 2.0]])
    independent = torch.tensor([[2.0, 5.0, 2.0]])
    joint = torch.tensor([[2.0, 6.0, 5.0]])
    g0 = torch.tensor([[True, True, False]])
    g1 = torch.tensor([[True, True, True]])
    u = torch.eye(3)
    bias = torch.tensor([3.0, 2.0, 1.0])
    base = (read * g0) @ u + bias
    edited = base + torch.tensor([[1.0, 0.0, 0.0]])
    native = (joint * g1) @ u + bias + torch.tensor([[0.0, 2.0, 3.0]])
    parts, diagnostics = residual_parts(
        base, edited, native, read, independent, joint, g0, g1, u, bias
    )
    torch.testing.assert_close(parts["unselected_independent"], torch.tensor([[0.0, 3.0, 0.0]]))
    torch.testing.assert_close(parts["joint_donor_context"], torch.tensor([[0.0, 1.0, 0.0]]))
    torch.testing.assert_close(parts["donor_gate_support"], torch.tensor([[0.0, 0.0, 5.0]]))
    torch.testing.assert_close(
        parts["differential_reconstruction"], torch.tensor([[0.0, 2.0, 3.0]])
    )
    torch.testing.assert_close(sum(parts.values()), native - edited)
    torch.testing.assert_close(diagnostics["all_joint_frozen"], (joint * g0) @ u + bias)


def test_fixed_coefficient_ranking_excludes_selected_atoms_and_stops_at_nonpositive_gain():
    residual = torch.tensor([[2.0, 1.0, 0.0], [2.0, -1.0, 0.0]])
    difference = torch.tensor([[2.0, 1.0, 2.0], [2.0, -1.0, 2.0]])
    directions = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ranking = select_rank_one(residual, difference, directions, excluded=[0], budget=4)
    assert [r["id"] for r in ranking] == [1]
    assert ranking[0]["sse_gain"] == 2.0
    assert ranking[0]["before"] - ranking[0]["after"] == ranking[0]["sse_gain"]


def test_frozen_span_diagnostic_retains_the_component_outside_active_support():
    residual = torch.tensor([[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]])
    mask = torch.tensor([[True, False, False], [False, False, False]])
    torch.testing.assert_close(
        fixed_support_span(residual, mask, torch.eye(3)), torch.tensor([4.0, 3.0])
    )
