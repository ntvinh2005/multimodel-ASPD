import math

import pytest
import torch
from torch import nn

from aspd.multimodel.cli.score_relational_confirmation import decision
from aspd.multimodel.cli.summarize_relational_composition import progress
from aspd.multimodel.posthoc.interval_isolation import MLPBoundary, RankOne
from aspd.multimodel.posthoc.relational_composition import matched_direction, replay_branches
from aspd.multimodel.v3 import relational_composition as design
from aspd.multimodel.v3 import relational_confirmation as confirmation


def test_discovery_groups_preserve_pair_cells_and_holdout_background():
    seen = set()
    groups = list(design.examples(610364090))
    assert [index for index, _ in groups] == list(range(520, 528))
    for _, rows in groups:
        assert len(rows) == len(design.DESCRIPTIONS) * len(design.CONDITIONS)
        for row in rows:
            assert row["split"] == "discovery"
            assert row["prompt"] not in seen
            seen.add(row["prompt"])
        for domain in design.DESCRIPTIONS:
            conditions = {
                r["metadata"]["condition"]: r for r in rows if r["metadata"]["domain"] == domain
            }
            ref = conditions["reference"]["metadata"]
            other = conditions["first_changed"]["metadata"]
            assert other["second"] == ref["second"] and other["first"] != ref["first"]
            other = conditions["second_changed"]["metadata"]
            assert other["first"] == ref["first"] and other["second"] != ref["second"]
            assert (
                conditions["unrelated_labels"]["prompt"].replace("unrelated", "related")
                == conditions["reference"]["prompt"]
            )
            assert (
                conditions["unrelated_labels_second"]["prompt"].replace("unrelated", "related")
                == conditions["second_changed"]["prompt"]
            )


class NativeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(3, 4, dtype=torch.float64)
        self.up = nn.Linear(3, 4, dtype=torch.float64)
        self.down = nn.Linear(4, 3, dtype=torch.float64)
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.down(self.activation(self.gate(x)) * self.up(x))


@torch.no_grad()
def test_same_boundary_factorial_agrees_with_independent_native_hooks():
    torch.manual_seed(2006)
    model = NativeMLP().eval()
    x = torch.tensor([-1.5, 2.3, 4.2], dtype=torch.float64)
    g, u = model.gate(x), model.up(x)
    h = model.activation(g) * u
    clean = MLPBoundary(x, g, u, h, model(x))
    down = RankOne(
        torch.tensor([0.47, -0.31, 0.83, -0.22]), torch.tensor([0.21, 0.55, -0.73]), True
    )
    gate_write = torch.tensor([0.34, 0.15, 0.43, -0.51], dtype=torch.float64)
    up_write = torch.tensor([0.90, -1.10, 0.30, -1.00], dtype=torch.float64)
    zero = torch.zeros_like(gate_write)
    for dw_gate, dw_up in (
        (zero, zero),
        (gate_write, zero),
        (zero, up_write),
        (gate_write, up_write),
    ):
        seen = {}
        gate_h = model.gate.register_forward_hook(lambda _, a, y, d=dw_gate: y + d)
        up_h = model.up.register_forward_hook(lambda _, a, y, d=dw_up: y + d)

        def measure(_, args, saved=seen):
            saved["h"] = args[0]

        down_h = model.down.register_forward_pre_hook(measure)
        try:
            model(x)
        finally:
            for handle in (gate_h, up_h, down_h):
                handle.remove()
        result = replay_branches(clean, model.activation, down, dw_gate, dw_up)
        expected = float(seen["h"] @ down.read.double() - h @ down.read.double())
        assert result.delta == pytest.approx(expected, abs=1e-14)
        assert result.down_write_delta_norm == pytest.approx(
            abs(expected) * float(down.write.double().norm())
        )
    assert replay_branches(clean, model.activation, down, zero, zero).delta == 0
    assert (
        replay_branches(
            clean, model.activation, RankOne(down.read, down.write, False), gate_write, up_write
        ).delta
        == 0
    )


def test_matched_norm_control_is_deterministic_and_orthogonal():
    x = torch.tensor([0.0, -4.0, 3.0, 5.0], dtype=torch.float64)
    control = matched_direction(x, seed=31415)
    assert torch.equal(control, matched_direction(x, seed=31415))
    assert math.isclose(float(control.norm()), float(x.norm()))
    assert abs(float(control @ x)) < 1e-12
    assert torch.equal(matched_direction(torch.zeros_like(x), seed=31415), torch.zeros_like(x))


@pytest.mark.parametrize("gap", [-1.25, 1.25])
def test_donor_progress_respects_direction_and_overshoot(gap):
    assert progress(gap, gap) == abs(gap)
    assert progress(0.0, gap) == 0
    assert progress(-gap, gap) == -abs(gap)
    assert progress(3 * gap, gap) == -abs(gap)


def test_fresh_confirmation_background_and_prompt_design_are_disjoint():
    old = {row["prompt"] for _, rows in design.examples(610364090) for row in rows}
    families = list(confirmation.examples(610364100))
    assert [pool for pool, _ in families] == list(range(528, 536))
    fresh = {row["prompt"] for _, rows in families for row in rows}
    assert len(fresh) == 224
    assert old.isdisjoint(fresh)


def test_confirmation_criteria_require_independent_support_and_control_superiority():
    rows = [
        {
            "family": n,
            "target_clean_active": True,
            "target_donor_active": True,
            "same_receiver_tokens": True,
            "recipient_site": {"position": 7},
            "donor_site": {"position": 7},
            "donor_e": -2.0,
            "recipient_e": -1.0,
            "scale": 1.0,
            "target_eager_disagreement": 0.01,
            "arms": {
                "patch_joint": {
                    "delta": -0.7,
                    "w": 0.7,
                    "over_eager_disagreement": True,
                    "up_applied_norm": 0.5,
                    "gate_applied_norm": 0.5,
                },
                "norm_control_joint": {"delta": -0.01},
                "active_control_joint": {"delta": 0.1},
            },
        }
        for n in range(8)
    ]
    rules = {
        "minimum_eligible_families": 6,
        "minimum_joint_control_pairs_each": 6,
        "minimum_fraction_directional_and_resolved": 0.75,
    }
    hypothesis = {"arm": "patch_joint"}
    assert decision(rows, hypothesis, rules)["decision"] == "passes_frozen_criteria"
    assert decision(rows[:5], hypothesis, rules)["decision"] == "insufficient_support"
    for r in rows[:4]:
        r["arms"]["patch_joint"]["over_eager_disagreement"] = False
    assert decision(rows, hypothesis, rules)["decision"] == "fails_frozen_criteria"
