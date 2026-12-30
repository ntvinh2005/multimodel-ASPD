"""Test exact native scaling, control budgets and arithmetic interpretation."""

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import classify
from experiments.toy_amplify_v1.edit import apply
from experiments.toy_amplify_v1.metrics import paired


class Tap:
    def run(self, tokens, edit=None):
        x = tokens.float()
        y = 3 * x
        override = edit((0, "v_proj"), x, y) if edit else None
        return y if override is None else override, None, None


def test_amplification_preserves_native_write_and_fixed_support():
    x = torch.tensor([[[2.0], [1.0]], [[3.0], [4.0]]])
    ones = torch.ones((1, 1))
    support = {("PRE", 0): torch.tensor([[True], [False]])}
    groups = {(0, "v_proj"): [(0, "PRE", [0], ones, ones)]}
    base, _ = apply(Tap(), x, support, groups, 1.0)
    enhanced, cost = apply(Tap(), x, support, groups, 1.5)
    assert torch.equal(base, 3 * x)
    expected = base.clone()
    expected[0, 0] += 1.0
    assert torch.equal(enhanced, expected)
    torch.testing.assert_close(cost[0, "v_proj", 0], torch.tensor([1.0, 0.0]))
    controlled, paid = apply(
        Tap(), x, support, groups, 1.5, budgets={(0, "v_proj", 0): torch.tensor([2.0, 2.0])}
    )
    expected[0, 0] += 1.0
    assert torch.equal(controlled, expected)
    assert paid[0, "v_proj", 0].tolist() == [2.0, 0.0]


def test_only_live_carries_count_as_propagation_and_mixed_needs_a_kill():
    assert classify((1, 1, 1, 0, 0)) == ("no_carry", False)
    assert classify((2, 0, 1, 1, 1)) == ("one_step", True)
    assert classify((2, 1, 1, 1, 1)) == ("four_hop", False)
    assert classify((2, 1, 1, 0, 2)) == ("two_hop", True)


def test_paired_accounting_distinguishes_corrections_corruption_and_zero_headroom():
    y = np.zeros((4, 6), dtype=int)
    base = y.copy()
    base[0, 1] = 1
    changed = y.copy()
    changed[1, 1] = 1
    mask = np.zeros_like(y, dtype=bool)
    scored = paired(changed, base, base, y, mask, mask, np.zeros(4), draws=80)
    assert scored["corrected"] == scored["corrupted"] == 1
    assert scored["difference"]["exact"] == 0.0
    assert scored["edited"]["propagation"] is None
    ceiling = paired(changed, y, y, y, mask, mask, np.zeros(4), draws=80)
    assert ceiling["relative_error_reduction"] is None


def test_anchor_support_slices_full_native_token_order_by_physical_site():
    from experiments.toy_amplify_v1.run import anchor_gates

    class World:
        def states(self, x, models):
            return {m: {"PRE": x.reshape(-1, 1)} for m in models}, None, None, None

    class Encoder:
        def code(self, states):
            return states[4] - 1.0

    x = torch.tensor([[0, 1, 2], [3, 2, 0]])
    g = anchor_gates(World(), {"PRE": Encoder()}, [4], x, {"PRE": [0, 2]})
    assert g["PRE", 0].tolist() == [[False], [True]]
    assert g["PRE", 2].tolist() == [[True], [False]]
