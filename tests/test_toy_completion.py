"""CPU correctness fixtures, not a new scientific toy-model benchmark."""
import json
from pathlib import Path

import pytest
import torch

from experiments.toy_completion_v1.cases import matched_cases
from experiments.toy_completion_v1.core import (
    contribution,
    legacy_modules,
    matrix_edit,
    module_for,
    sequence_edge,
)
from experiments.toy_completion_v1.diagnostics import merge_moments, moments, summarize_moments
from experiments.toy_completion_v1.refit import optimize


@pytest.fixture(scope="module")
def archive():
    return legacy_modules(Path(__file__).resolve().parents[1] / "evaluations/minhdatle/toy_models/code")


@pytest.fixture
def world(tmp_path, archive):
    P, _ = archive
    import model as M
    torch.set_num_threads(2)
    specs = {"9": dict(group="TEST_ONLY", rule="sum", seed=19, d=16, layers=2,
                      heads=2, d_ff=32, act="silu")}
    (tmp_path / "population.json").write_text(json.dumps(specs))
    torch.save(M.build_spec(specs["9"]).state_dict(), tmp_path / "model_09.pt")
    w = P.World(str(tmp_path), torch.device("cpu"), site_mode="four_site_out")
    c = P.Comps(w, 4).requires_grad_(False)
    x = torch.tensor([[1, 2, 3, 4, 5, 10, 5, 4, 3, 2, 1, 11, 12, 12, 12, 12, 12, 12]])
    g = {p: torch.ones(1, 18, 4, dtype=torch.bool) for p in w.sites}
    return w, c, x, g


def test_rank_one_matches_explicit_dense_operators_and_zero_support():
    torch.manual_seed(7)
    x, U, V = torch.randn(2, 3, 5), torch.randn(4, 7), torch.randn(4, 5)
    gate = torch.randint(0, 2, (2, 3, 4)).bool()
    u = U / U.norm(dim=1, keepdim=True)
    expected = sum(gate[..., i:i + 1] * (x @ (u[i, :, None] @ V[i, None, :]).T) for i in range(4))
    torch.testing.assert_close(contribution(x, U, V, gate), expected)
    assert torch.equal(contribution(x, U, V, torch.zeros_like(gate)), torch.zeros(2, 3, 7))
    torch.testing.assert_close(contribution(x, U, V, gate, [0, 2]),
                               contribution(x, U, V, gate, [0]) + contribution(x, U, V, gate, [2]))


def test_four_site_replacement_routes_physical_matrix_and_bias(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    with torch.no_grad():
        _, _, xy = tap.run(tokens, want_xy=True)
        for matrix in tap.mats:
            x, y = xy[matrix]
            shape = (1, tokens.shape[1], x.shape[-1])
            x, y = x.view(shape), y.view(1, tokens.shape[1], -1)
            callback = matrix_edit(comps, 9, w.site_of, gates, {matrix})
            comps.b[f"9|{matrix[0]}|{matrix[1]}"].fill_(.3)
            expected = comps.yhat(9, matrix, x, gates[w.site_of[matrix[1]]].float())
            torch.testing.assert_close(callback(matrix, x, y), expected)
            other = next(j for j in tap.mats if j != matrix)
            assert callback(other, x, y) is None
            ablate = matrix_edit(comps, 9, w.site_of, gates, {matrix}, features=[1], operation="ablate")
            key = f"9|{matrix[0]}|{matrix[1]}"
            expected_delta = contribution(x, comps.U[key], comps.V[key], gates[w.site_of[matrix[1]]], [1])
            torch.testing.assert_close(y - ablate(matrix, x, y), expected_delta)


def test_hook_intervention_changes_only_chosen_token_and_removes_hooks(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    matrix = (0, "v_proj")
    gate = {p: torch.zeros_like(g) for p, g in gates.items()}
    gate[w.site_of[matrix[1]]][:, 2, 1] = True
    with torch.no_grad():
        _, _, baseline = tap.run(tokens, want_xy=True)
        before = {k: v.clone() for k, v in tap.net.state_dict().items()}
        cb = matrix_edit(comps, 9, w.site_of, gate, {matrix}, features=[1], operation="ablate")
        outputs = []
        h = module_for(tap, matrix).register_forward_hook(lambda _m, _args, out: outputs.append(out.detach().clone()))
        try:
            tap.run(tokens, edit=cb)
        finally:
            h.remove()
        clean_y = baseline[matrix][1].view(1, 18, -1)
        delta = clean_y - outputs[0]
        assert delta[:, 2].abs().sum() > 0
        assert torch.equal(delta[:, [i for i in range(18) if i != 2]], torch.zeros(1, 17, delta.shape[-1]))
        for k, v in tap.net.state_dict().items():
            assert torch.equal(v, before[k])


def test_equation_edge_full_context_matches_small_finite_difference(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    args = (tap, comps, gates, (0, "v_proj"), (1, "down_proj"), 1, 2, tokens, 15)
    result = sequence_edge(*args, fraction=1e-3)
    torch.testing.assert_close(result["finite_effect"] / 1e-3, result["first_order_context"], rtol=.04, atol=2e-4)
    assert result["first_order_by_token"][:, :15].abs().sum() > 0
    assert torch.equal(result["first_order_by_token"][:, 16:], torch.zeros(1, 2))
    zero = {p: torch.zeros_like(g) for p, g in gates.items()}
    z = sequence_edge(tap, comps, zero, (0, "v_proj"), (1, "down_proj"), 1, 2, tokens, 15)
    assert torch.equal(z["finite_effect"], torch.zeros(1))
    assert tap.edit is None


def test_context_scope_is_additive_for_first_order_edges(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    args = (tap, comps, gates, (0, "v_proj"), (1, "down_proj"), 1, 2, tokens, 15)
    total = sequence_edge(*args)
    first = sequence_edge(*args, source_positions=list(range(8)))
    second = sequence_edge(*args, source_positions=list(range(8, 18)))
    torch.testing.assert_close(total["first_order_context"], first["first_order_context"] + second["first_order_context"])
    with pytest.raises(ValueError, match="outside"):
        sequence_edge(*args, source_positions=[-1])


def test_fvu_accumulation_matches_pooled_not_batch_average():
    torch.manual_seed(41)
    x = torch.randn(15, 4)
    x[7:] += 20
    err = torch.randn_like(x) * .1
    accumulated = merge_moments(moments(x[:7], err[:7]), moments(x[7:], err[7:]))
    actual = summarize_moments(accumulated)
    expected = float(err.double().square().sum() / (x.double() - x.double().mean(0)).square().sum())
    assert actual["fvu"] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("split", ["discovery", "validation", "confirmation"])
def test_existing_counterfactuals_keep_donors_in_split_and_preserve_computation(archive, split):
    P, _ = archive
    import data
    code = Path(P.__file__).parent
    cases = matched_cases(code, data, 6, 4, 1, split, 20261228)
    for key in ("ER", "EC", "ES"):
        assert data.in_split(cases["D"], cases[key], split).all()
    variables = [data.variables(cases["D"], cases[key]) for key in ("ER", "EC", "ES")]
    assert (variables[0]["c"][:, 4] != variables[1]["c"][:, 4]).all()
    assert (variables[0]["c"][:, 4] == variables[2]["c"][:, 4]).all()
    changed = cases["ER"] != cases["EC"]
    assert (changed.sum(1) == 1).all()
    assert changed[:, 1].all()
    assert len(set(i for row in cases["input_ids"] for i in row)) == 18


def test_refit_updates_only_the_selected_existing_operator(world, archive):
    w, comps, _, _ = world
    P, _ = archive
    key = "9|1|down_proj"
    before = {k: v.clone() for k, v in comps.state_dict().items()}
    X = torch.randn(32, 32)
    Y = torch.randn(32, 16)
    G = torch.ones(32, 4, dtype=torch.bool)
    done, history, _, _ = optimize(P, comps, key, X, Y, G, steps=2, batch_size=16, lr=5e-4)
    assert done == 2 and len(history) == 2
    changed = {k for k, v in comps.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {f"{store}.{key}" for store in ("U", "V", "b")}
