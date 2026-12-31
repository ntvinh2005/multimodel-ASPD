import torch

from experiments.toy_donor_guided_v1.adapters import (
    Gated,
    gate_metrics,
    logistic,
    procrustes,
    read_metrics,
    ridge,
)
from experiments.toy_donor_guided_v1.run import audit_budget, select
from experiments.toy_transplant_v1.edit import Operator


def test_paired_linear_adaptation_uses_donor_reads_and_output_rotation():
    x = torch.randn(128, 4, generator=torch.Generator().manual_seed(9))
    expected = torch.tensor([1., -2., .3, .5])
    coefficients = (x @ expected)[:, None]
    adapted = ridge(x[:96], coefficients[:96])
    assert read_metrics(x[96:] @ adapted.T, coefficients[96:])["fvu"] < .0001
    rotation = torch.tensor([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 0., 1.], [0., 0., 1., 0.]])
    y = (x + 4) @ rotation + 5
    observed, dm, rm = procrustes(x[:96], y[:96])
    torch.testing.assert_close(observed, rotation)
    torch.testing.assert_close((x[96:]-dm) @ observed, y[96:]-rm)
    torch.testing.assert_close((expected @ observed).norm(), expected.norm())


def test_recipient_gate_is_live_and_constant_targets_are_retained():
    x = torch.linspace(-2., 2., 100).view(-1, 1)
    target = torch.cat((x > 0., torch.ones_like(x, dtype=torch.bool),
                        torch.zeros_like(x, dtype=torch.bool)), dim=1)
    gate, bias = logistic(x[::2], target[::2])
    op = Operator(torch.ones(3, 1), torch.eye(3))
    live = Gated(op, gate, bias)
    p = live.support(x[1::2])
    assert gate_metrics(p[:, 0], target[1::2, 0])["agreement"] > .95
    assert p[:, 1].all() and not p[:, 2].any()
    torch.testing.assert_close(live.write(x[1::2]), x[1::2] * p)


def test_predeclared_selection_prefers_safe_arms_and_counts_gate_zeros():
    data = [{"lambda": d, "native": {"no_carry": 1.}, "static": {"carry": s, "no_carry": n},
             "gated": {"carry": g, "no_carry": a}}
            for d, s, n, g, a in [(0., .34, 1., .34, 1.), (.1, .34, 1., .36, .995),
                                   (.25, .38, .91, .37, .96)]]
    assert select(data) == {"lambda": .1, "treatment": "gated", "passes_discovery_no_carry": True}
    direct = torch.tensor([[1., .5], [1., 1.]]).numpy()
    sparse = direct.copy()
    sparse[0, 0] = 0.
    got = audit_budget({"direct_norms": direct, "gated_norms": sparse})["gated"]
    assert got["nonzero"] == got["within_1pct"] == 3
    assert got["reference_nonzero"] == 4 and got["active_over_budget"] == 0
