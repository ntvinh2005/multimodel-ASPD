"""Tests for Experiment A pairing, active controls, and exact replay boundaries."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from aspd.multimodel.cli.measure_temporal_context_roles import MEMBERS, freeze_controls
from aspd.multimodel.posthoc.ids import ComponentId, MatrixId
from aspd.multimodel.v3.temporal_context_replay import Intervention, replay
from aspd.multimodel.v3.temporal_context_roles import candidate_groups


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.o = nn.Linear(1, 1, bias=False)
        self.gate = nn.Linear(1, 1, bias=False)
        self.up = nn.Linear(1, 1, bias=False)
        self.down = nn.Linear(1, 1, bias=False)
        self.v = nn.Linear(1, 1, bias=False)
        for layer in (self.o, self.gate, self.up, self.down, self.v):
            nn.init.ones_(layer.weight)

    def forward(self, x):
        attention = self.o(self.v(x))
        residual = x + attention
        return residual + self.down(self.gate(residual) * self.up(residual))


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([ToyBlock(), ToyBlock()])

    def forward(self, input_ids, **_):
        x = input_ids.unsqueeze(-1).float()
        for layer in self.model.layers:
            x = layer(x)
        return x


O_COMPONENT = ComponentId.from_key("gemma.L00.o/0")
GATE = ComponentId.from_key("gemma.L00.mlp_gate/1")
DOWN = ComponentId.from_key("gemma.L00.mlp_down/1")
V = ComponentId.from_key("gemma.L01.v/0")


def toy_inputs():
    model = ToyModel()
    specs = []
    factors = {}
    for layer in range(2):
        for name in ("o", "mlp_gate", "mlp_up", "mlp_down", "v"):
            matrix = MatrixId("gemma", layer, name)
            specs.append(SimpleNamespace(matrix=matrix, module_path=f"model.layers.{layer}.{name.removeprefix('mlp_')}",
                                         output_slice=None, d_out=1))
            factors[matrix] = (torch.ones(2, 1), torch.ones(2, 1))
    return model, specs, factors


def test_replay_removes_o_native_write_and_restores_only_down_mediator():
    model, specs, factors = toy_inputs()
    gates = {c.gate: True for c in (O_COMPONENT, GATE, DOWN, V)}
    arms = [Intervention("no_op", O_COMPONENT, 0), Intervention("remove", O_COMPONENT, 1),
            Intervention("restore", O_COMPONENT, 1, restore=True)]
    result = replay(model, specs, factors, (2, 9), 0, (GATE, DOWN, V), gates, arms, mediator=DOWN)
    assert result["outside_write_max_abs"] == 0
    assert result["receiver"][GATE.key]["coefficient"] == [4, 4, 2, 2]
    assert result["receiver"][DOWN.key]["coefficient"] == [16, 16, 4, 4]
    assert result["receiver"][V.key]["coefficient"] == [20, 20, 6, 18]
    assert result["down_write_l2"] == [0, 0, 12, 0]
    assert result["realized_source_norm"] == {"no_op": 0, "remove": 2, "restore": 2}


def test_replay_respects_order_and_receiver_support():
    model, specs, factors = toy_inputs()
    gates = {O_COMPONENT.gate: True, GATE.gate: False}
    result = replay(model, specs, factors, (2, 9), 0, [GATE], gates, [Intervention("remove", O_COMPONENT, 1)])
    assert result["receiver"][GATE.key]["coefficient"] == [0, 0]
    assert result["receiver"][GATE.key]["projection"] == [4, 2]
    with pytest.raises(ValueError, match="downstream"):
        replay(model, specs, factors, (2, 9), 0, [O_COMPONENT], gates, [Intervention("invalid", GATE, 1)])


def test_native_mlp_edge_keeps_parallel_up_projection_clean():
    model, specs, factors = toy_inputs()
    result = replay(model, specs, factors, (2, 9), 0, [DOWN], {GATE.gate: True},
                    [Intervention("no_op", GATE, 0), Intervention("half", GATE, 0.5)])
    assert result["receiver"][DOWN.key]["coefficient"] == [16, 16, 8]


def test_discovery_and_holdout_use_disjoint_main_expressions_and_prose():
    discovery, heldout = [list(candidate_groups(split)) for split in ("discovery", "heldout")]
    assert {g[0]["expression"] for g in discovery}.isdisjoint(g[0]["expression"] for g in heldout)
    assert {g[0]["prompt"].split(" Recorded value: ")[0] for g in discovery}.isdisjoint(
        g[0]["prompt"].split(" Recorded value: ")[0] for g in heldout)
    for group in discovery + heldout:
        main = [r for r in group if r["surface"] == "day_month"]
        assert len({r["expression"] for r in main}) == 1
        assert len({r["id"] for r in group}) == len(group)
        assert all(r["boundaries"]["complete"] == len(r["prompt"]) for r in group)
        assert len({r["role"] for r in main}) == 5


def test_smollm_role_output_cannot_influence_prior_layer_components():
    o, first, down, terminal = MEMBERS["smol"]
    assert not o.matrix.is_upstream_of(first.matrix)
    assert not o.matrix.is_upstream_of(down.matrix)
    assert o.matrix.is_upstream_of(terminal.matrix)


def test_control_selection_rejects_inactive_controls():
    peers = {m: [ComponentId(components[0].matrix, n) for n in (8, 9, 10)]
             for m, components in MEMBERS.items()}
    rows = [
        {"model": m, "group": str(i), "wording": "plain", "role": role, "active": [False, True, True],
         "strength": [1.0, 10.0, 1.2], "source_active": True, "source_strength": 1.0}
        for m in peers for i in range(4) for role in ("calendar", "warehouse")
    ]
    frozen = freeze_controls(peers, rows)
    assert {m: [r["component"] for r in result] for m, result in frozen.items()} == {
        m: [cs[2].key, cs[1].key] for m, cs in peers.items()}
