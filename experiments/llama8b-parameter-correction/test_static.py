"""Local oracles for factor orientation, BF16 mutation, and bounded phase admission."""
import json
from pathlib import Path

import pytest
import torch

from correction import Direction, calibration, difference, group_sites, random_direction
from freeze import plan
from run import dense_blocks, patched, specification, update_receipt


def test_operator_is_difference_of_physical_dyads():
    values = {("base", "U"): torch.tensor([[1., 2., 3.]]),
              ("base", "V"): torch.tensor([[2., -1.]]),
              ("finance", "U"): torch.tensor([[3., 1., 2.]]),
              ("finance", "V"): torch.tensor([[-1., 3.]])}
    term = difference(values, [0])
    expected = (torch.outer(values["base", "U"][0], values["base", "V"][0])
                - torch.outer(values["finance", "U"][0], values["finance", "V"][0]))
    assert torch.equal(term.block(0, 3), expected)
    assert term.shape == (3, 2)
    x = torch.tensor([2., 3.])
    assert torch.equal(term.block(0, 3) @ x, expected @ x)


def test_random_control_handles_cancellation_and_rank():
    d = Direction(torch.tensor([[1., 0., 0.], [-1., 0., 0.], [0., 1., 2.]]),
                  torch.tensor([[1., 1.], [1., 1.], [2., -1.]]))
    r, summary = random_direction(d, 33)
    assert summary["rank"] == 1
    assert torch.linalg.matrix_rank(r.block(0, 3)) == 1
    assert torch.linalg.matrix_norm(r.block(0, 3)).item() == pytest.approx(summary["frobenius"])
    assert r.sha256() == random_direction(d, 33)[0].sha256()


def test_bf16_write_uses_original_not_accumulated_delta():
    base = torch.tensor([[1., .008], [.1, -2.]], dtype=torch.bfloat16)
    direction = torch.tensor([[.01, -.0001], [.02, .001]])
    result = torch.empty_like(base)
    receipt = update_receipt(base, dense_blocks(base, direction, .5), result)
    expected = (base.float() + .5 * direction).to(torch.bfloat16)
    assert torch.equal(result, expected)
    assert receipt["effective_norm"] == pytest.approx((expected.float() - base.float()).norm().item())
    assert receipt["rounding_error_norm"] > 0
    assert receipt["changed_entries"] < receipt["nonzero_intended_entries"]
    no_op = update_receipt(base, dense_blocks(base, direction, 0), result)
    assert torch.equal(result, base) and no_op["effective_norm"] == 0


def test_native_interpolation_uses_effective_norm():
    w = torch.tensor([[1., -2.], [3., -4.]], dtype=torch.bfloat16)
    direction = torch.tensor([[.125, -.25], [-.5, .5]])

    def measure(a):
        return update_receipt(w, dense_blocks(w, direction, a))

    scale, got, matched = calibration(measure, measure(.125)["effective_norm"], 1, 12, .05)
    assert matched
    assert scale == pytest.approx(.125, abs=.04)
    assert got["effective_norm"] == pytest.approx(measure(.125)["effective_norm"], rel=.05)
    scale, _, matched = calibration(measure, 10, 1, 12, .05)
    assert scale == 1 and not matched


def test_patch_restores_after_interrupted_condition(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16))
    initial = model[0].weight.detach().clone()

    def fake_edit(weight, *unused):
        weight.fill_(42.)
        return {"effective_norm": 42.}

    monkeypatch.setattr("run.edit", fake_edit)
    with pytest.raises(RuntimeError, match="interrupted"):
        with patched(model, None, {"directions": {"some": {"0": {}}}}, "some", .25,
                     "guided", None, {}, {}):
            assert torch.equal(model[0].weight, torch.full_like(initial, 42.))
            raise RuntimeError("interrupted")
    assert torch.equal(model[0].weight, initial)


def test_registry_preserves_sites_and_prelocks_counts(tmp_path):
    lock = plan()
    distinct = set()
    for name, records in lock["profiles"].items():
        scope = group_sites(records)
        for site, ids in scope.items():
            distinct.add(site)
            compare = lock["component_controls"][name][site]
            assert not set(ids) & set(compare)
            assert [idx >= 6144 for idx in ids] == [idx >= 6144 for idx in compare]
    assert len(distinct) == 17
    receipt = {"protocol_sha256": "s", "compact_bundle_sha256": "b"}
    tasks, conditions = specification(lock, "screen", "finance", receipt, None)
    generations = sum(1 if r["greedy"] else 2 for r in tasks) * len(conditions)
    assert generations == lock["bounded_gpu"]["screen_finance_generations"]
    decision = tmp_path / "selection.json"
    decision.write_text(json.dumps({"status": "SELECTED", "owner": "finance", **receipt,
                                   "candidate": {"profile": "credit", "alpha": 0.25}}))
    with pytest.raises(ValueError, match="Finance decision"):
        specification(lock, "transfer", "medical", receipt, decision)
    heldout, arms = specification(lock, "confirm", "finance", receipt, decision)
    assert sum(1 if r["greedy"] else 2 for r in heldout) * len(arms) == 204
