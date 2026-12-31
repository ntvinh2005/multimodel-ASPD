import numpy as np
import pytest
import torch

from experiments.toy_transplant_ceiling_v1.engine import Plan, Runtime
from experiments.toy_transplant_ceiling_v1.fit import write_maps
from experiments.toy_transplant_ceiling_v1.run import choose, weak_only
from experiments.toy_transplant_v1.edit import Operator


def test_round_accepts_only_safe_meaningful_advances():
    def row(carry, no_carry):
        return {"plan": {"strength": 1.}, "scores": {"circuit": {"carry": carry, "no_carry": no_carry}}}

    winner = row(.369, .997)
    assert choose([row(.39, .98), row(.363, .999), winner], .36, .99) == winner
    assert choose([row(.39, .98), row(.363, .999)], .36, .99) is None
    assert weak_only(Plan("donor", gate="joint")).gate == "recipient"


def test_paired_maps_keep_matrix_and_rank_one_factor_geometry():
    x = torch.randn(144, 4, generator=torch.Generator().manual_seed(19))
    y = x[:, [1, 0, 3, 2]] + 3.
    states = (x[:, 0] > 0).float()
    local = torch.where(x[:, 2] > 0, 8, 9)
    maps = write_maps(x, y, states, local)
    expected = y-y.mean(0)
    torch.testing.assert_close((x-x.mean(0))@maps["orthogonal"], expected)
    assert set(maps) == {"orthogonal", "ridge", "contrast"}
    assert all(b.shape == (4,4) for b in maps.values())


class ToyProjection:
    def run(self, tokens, edit=None):
        x = torch.ones((len(tokens), 18, 2))
        y = torch.zeros_like(x)
        if edit:
            y = edit((1, "o_proj"), x, y)
        return y, None, None


def test_live_direction_matches_budget_and_zero_gate():
    key = (1, "o_proj", 12)
    op = Operator(torch.tensor([[1., 0.]]), torch.tensor([[0., 2.]]))
    base = {"static": {key: op}, "random_static": {key: op}}
    adapters = {"groups": {"receiver": [key]}, "shifted": {key: key}}
    run = Runtime(ToyProjection(), base, adapters)
    ids = torch.zeros((2,18), dtype=torch.long)
    p = Plan("g")
    budgets = {key: torch.tensor([.4,.2])}
    values = {12: torch.tensor([[1.],[0.]])}
    scores, actual = run.inject(ids, p, "circuit", budgets, values, record=True)
    torch.testing.assert_close(actual[key].norm(dim=-1), torch.tensor([.4, 0.]))
    assert np.count_nonzero(scores.numpy()) == 1
    with pytest.raises(ValueError, match="Oracle"):
        run.gates(ids, Plan("o", gate="oracle"), {})
