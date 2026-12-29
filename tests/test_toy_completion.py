"""CPU correctness fixtures, not a new scientific toy-model benchmark."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.toy_completion_v1.cases import excluded_input_ids, matched_cases
from experiments.toy_completion_v1.circuits import parent_summary, path_effects
from experiments.toy_completion_v1.core import (
    coefficient_change_parts,
    context_parents,
    contribution,
    group_edit,
    legacy_modules,
    matrix_edit,
    module_for,
    node_edit,
    sequence_edge,
)
from experiments.toy_completion_v1.diagnostics import merge_moments, moments, summarize_moments
from experiments.toy_completion_v1.discover import (
    binary_auroc_from_counts,
    select_candidates,
    tensor_state_sha,
)
from experiments.toy_completion_v1.q1 import (
    feature_effects,
    input_record,
    q1_summary,
    sample_inputs,
)
from experiments.toy_completion_v1.refit import optimize
from experiments.toy_completion_v1.screen import functional_roots
from experiments.toy_complex_v1.cases import make_case
from experiments.toy_complex_v1.integrated import factorial_cases
from experiments.toy_distributed_v1.intervene import Arm, contexts
from experiments.toy_distributed_v1.run import interaction
from experiments.toy_shared_v1.cases import make_pairs
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, slots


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


def test_state_fingerprint_handles_scalar_thresholds_and_detects_changes():
    state = {"theta": torch.tensor(.2), "projection": torch.eye(3)}
    before = tensor_state_sha(state)
    assert before == tensor_state_sha({k: v.clone() for k, v in state.items()})
    state["theta"] += .1
    assert before != tensor_state_sha(state)


def test_binary_gate_auc_handles_ties_and_insufficient_contexts():
    assert binary_auroc_from_counts(torch.tensor([10.]), torch.tensor([10.]), 20, 20).item() == .5
    assert torch.isnan(binary_auroc_from_counts(torch.tensor([1.]), torch.tensor([1.]), 1, 1)).all()


def test_candidate_selection_needs_no_model_membership_labels(archive, monkeypatch):
    import data

    import experiments.toy_completion_v1.discover as discovery
    P, _ = archive
    # Technical selector fixture only: no parameter-level benchmark or source training.
    world = SimpleNamespace(sites=["PRE"], dev="cpu")
    enc = {"PRE": SimpleNamespace(C=4)}

    def known_gates(_world, _enc, _S0, tokens):
        D, E = tokens[:, :5].flip(1), tokens[:, 6:11].flip(1)
        carries = data.variables(D, E)["c"]
        gates = torch.zeros(len(tokens), 18, 4, dtype=torch.bool)
        for digit in range(1, 7):
            gates[:, data.qpos(digit), 0] = carries[:, digit].bool()
            gates[:, data.qpos(digit), 1] = ~carries[:, digit].bool()
        gates[:, :, 2] = True
        return {"PRE": gates}

    monkeypatch.setattr(discovery, "frozen_gates", known_gates)
    candidates, _ = select_candidates(world, enc, [], Path(P.__file__).parent, data,
                                      per_digit=8, seed=77)
    for rows in candidates.values():
        assert {row["feature"] for row in rows} == {0, 1}
        assert all(row["binary_gate_auroc"] == 1 for row in rows)


def test_component_group_clamp_restores_exact_donor_coefficients(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    matrix = (1, "down_proj")
    site = w.site_of[matrix[1]]
    key = "9|1|down_proj"
    with torch.no_grad():
        _, _, xy = tap.run(tokens, want_xy=True)
        x, y = xy[matrix]
        x, y = x.view(1, 18, -1), y.view(1, 18, -1)
        selected = {site: [0, 2]}
        current = (x @ comps.V[key][[0, 2]].T) * gates[site][..., [0, 2]]
        callback = group_edit(comps, 9, w.site_of, gates, selected, mode="clamp",
                              donor_coefficients={matrix: current.clone()})
        torch.testing.assert_close(callback(matrix, x, y), y)
        zero = group_edit(comps, 9, w.site_of, gates, selected, mode="clamp",
                          donor_coefficients={matrix: torch.zeros_like(current)})
        direct = matrix_edit(comps, 9, w.site_of, gates, {matrix}, features=[0, 2], operation="ablate")
        torch.testing.assert_close(zero(matrix, x, y), direct(matrix, x, y))


def test_group_controls_match_target_output_norm_without_touching_bias(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    matrix = (1, "down_proj")
    site = w.site_of[matrix[1]]
    with torch.no_grad():
        _, _, xy = tap.run(tokens, want_xy=True)
        x, y = xy[matrix]
        x, y = x.view(1, 18, -1), y.view(1, 18, -1)
        selected = {site: [0, 1]}
        ablate = group_edit(comps, 9, w.site_of, gates, selected)
        direction = torch.randn(y.shape[-1])
        direction /= direction.norm()
        random = group_edit(comps, 9, w.site_of, gates, selected, mode="random_control",
                            random_vectors={matrix: direction})
        control = group_edit(comps, 9, w.site_of, gates, selected, mode="norm_control",
                             control_features={site: [2, 3]})
        target_norm = (y - ablate(matrix, x, y)).norm(dim=-1)
        torch.testing.assert_close((y - random(matrix, x, y)).norm(dim=-1), target_norm)
        torch.testing.assert_close((y - control(matrix, x, y)).norm(dim=-1), target_norm)


def test_gate_read_interaction_separation_is_exact_and_identifies_pure_gate_cues():
    read_r = torch.tensor([2., 3., 5., 7.])
    read_d = torch.tensor([11., 13., 17., 19.])
    gr = torch.tensor([0, 0, 1, 1], dtype=torch.bool)
    gd = torch.tensor([0, 1, 0, 1], dtype=torch.bool)
    p = coefficient_change_parts(read_r, read_d, gr, gd)
    torch.testing.assert_close(p["total"], p["gate_only"] + p["native_read_only"] + p["interaction"])
    pure_gate = coefficient_change_parts(read_r, read_r, gr, gd)
    assert torch.equal(pure_gate["native_read_only"], torch.zeros(4))
    torch.testing.assert_close(pure_gate["total"], pure_gate["gate_only"])


def test_batched_context_parents_equal_pairwise_edges_and_exclude_parallel_matrices(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    result = context_parents(tap, comps, gates, (1, "down_proj"), 2, tokens, 15)
    for matrix, feature in [((0, "v_proj"), 1), ((1, "up_proj"), 3)]:
        edge = sequence_edge(tap, comps, gates, matrix, (1, "down_proj"), feature, 2, tokens, 15)
        torch.testing.assert_close(result[matrix][..., feature], edge["first_order_by_token"], atol=1e-6, rtol=1e-5)
    earlier = context_parents(tap, comps, gates, (0, "k_proj"), 1, tokens, 15)
    assert earlier == {}
    assert tap.edit is None


def test_contextual_parent_selection_applies_per_input_topk_and_retains_cancellation():
    scores = {(0, "v_proj"): torch.tensor([[[10., 1.], [-10., 1.]], [[1., 0.], [1., 0.]]])}
    rows = parent_summary(scores, k=1)
    assert {r["feature"] for r in rows} == {0, 1}
    assert all(r["top10_input_count"] == 1 for r in rows)
    assert next(r for r in rows if r["feature"] == 0)["signed_context_mean"] == 1.


def test_node_restoration_reconstructs_clean_downstream_coefficient_under_upstream_edit(world):
    w, comps, tokens, gates = world
    tap = w.taps[9]
    a, b, fa, fb = (1, "down_proj"), (0, "v_proj"), 2, 1
    with torch.no_grad():
        _, _, xy = tap.run(tokens, want_xy=True)
        key = "9|1|down_proj"
        e_clean = xy[a][0].view(1, 18, -1) @ comps.V[key][fa]
        captured = []
        callback = node_edit(comps, 9, w.site_of, gates, [(b, fb, "ablate", None), (a, fa, "clamp", e_clean)])

        def edit(matrix, x, y):
            out = callback(matrix, x, y)
            if matrix == a:
                current = x @ comps.V[key][fa]
                captured.append((out - y, (e_clean - current)[..., None] * comps.unit_u(key)[fa]))
            return out

        tap.run(tokens, edit=edit)
        torch.testing.assert_close(*captured[0], atol=1e-7, rtol=1e-4)
        zero_restore = node_edit(comps, 9, w.site_of, gates, [(a, fa, "clamp", e_clean)])
        restored = tap.run(tokens, edit=zero_restore)[0]
        native = tap.run(tokens)[0]
        torch.testing.assert_close(restored, native)


def test_production_path_effects_accept_a_matrix_specific_parent(world, archive):
    w, comps, tokens, gates = world
    P, _ = archive
    import data
    cases = matched_cases(Path(P.__file__).parent, data, 8, 4, 1, "validation", 901)
    g = {p: torch.ones(8, 18, 4, dtype=torch.bool) for p in w.sites}
    result = path_effects(w, comps, 9, cases, {name: g for name in ("ER", "EC", "ES")},
                         dict(matrix=[1, "down_proj"], feature=2),
                         dict(matrix=[0, "v_proj"], feature=1), 3)
    assert len(result["raw"]["parent_ablate_restore_root"]["preference"]) == 8
    assert np_isfinite_tree(result["paired_evidence"])


def np_isfinite_tree(value):
    if isinstance(value, dict):
        return all(np_isfinite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(np_isfinite_tree(v) for v in value)
    return bool(torch.isfinite(torch.tensor(value)))


def test_confirmation_exclusion_round_trip_and_original_task_sampling(archive):
    P, _ = archive
    import taskdef
    task = taskdef.Addition()
    first = sample_inputs(task, 8, "confirmation", 37)
    excluded = excluded_input_ids(input_record(first, "confirmation", 37))
    assert len(excluded) == 8
    second = sample_inputs(task, 8, "confirmation", 37, excluded)
    assert not excluded.intersection(excluded_input_ids(input_record(second, "confirmation", 37)))


def test_original_q1_effects_and_insufficient_negative_labels(world, archive):
    w, comps, tokens, _ = world
    tokens = tokens.repeat(24, 1)
    gates = {site: torch.ones(24, 18, 4, dtype=torch.bool) for site in w.sites}
    tested = {site: list(range(4)) for site in w.sites}
    label = dict(site="MLP_IN", feature=1, family="token", cell="tok=1")
    random = {}
    for matrix in w.taps[9].mats:
        key = f"9|{matrix[0]}|{matrix[1]}"
        random[matrix] = torch.nn.functional.normalize(torch.ones(comps.U[key].shape[1]), dim=0)
    rows, raw = feature_effects(w, comps, 9, tokens, gates, [label], tested, random)
    assert rows[0]["firing_inputs"] == 24
    assert set(raw['MLP_IN:1']) == {'input_indices', 'feature', 'learned', 'random'}
    summary = q1_summary(rows, w.task, w.pop, {})
    assert summary['Q1a']['passed'] is False
    assert summary['Q1b_historical_reference']['passed'] is False
    assert summary['Q1b_qualified_reference']['status'] == 'INSUFFICIENTLY_POWERED'


def test_functional_root_screen_requires_all_controls_and_preserves_failed_candidates():
    rows=[]
    for feature, lower in enumerate(([2.,1.,1.], [5.,-1.,3.], [3.,2.,0.], [4.,3.,2.])):
        rows.append(dict(model=1,mechanism='carry_propagation',root=dict(matrix=[1,'o_proj'],feature=feature),
                         paired_evidence={key:dict(normal99_lower=value) for key,value in zip(
                             ['native_read_changed_minus_same','necessity_minus_norm_parameter_control','necessity_minus_norm_random_control'],lower,strict=True)}))
    roots=functional_roots(rows,budget=1)
    assert roots['carry_propagation:1'][0]['feature']==3
    assert len(rows)==4
    assert [r['validation_qualifies'] for r in rows]==[True,False,False,True]


def test_propagation_block_controls_edit_same_operand_and_stay_held_out(archive):
    import data

    code = Path(archive[0].__file__).parent
    for chain in (1, 4):
        positive, blocked, ids = contexts(code, data, 8, 6, chain, "confirmation", 102 + chain, set())
        pos, neg = positive[0], blocked[0]
        assert torch.equal(pos["EC"] - pos["ER"], neg["EC"] - neg["ER"])
        assert torch.equal(pos["ES"] - pos["ER"], neg["ES"] - neg["ER"])
        assert torch.equal(pos["D"] + pos["ER"] - neg["D"] - neg["ER"],
                           torch.tensor([0, 0, 0, 0, 1]).expand(8, -1))
        assert len({i for row in ids for i in row}) == 48
        for arm in (pos, neg):
            for key in ("ER", "EC", "ES"):
                assert data.in_split(arm["D"], arm[key], "confirmation").all()


def test_group_ablation_matches_archived_matrix_hook_and_clean_restoration(world):
    w, comps, sample, gate = world
    tap = w.taps[9]
    tokens = {key: sample for key in ("ER", "EC", "ES")}
    gates = {key: gate for key in tokens}
    arm = Arm(tap, comps, tokens, gates, 15, torch.tensor([1]), torch.tensor([2]))
    matrix = (1, "o_proj")
    group = [(*matrix, c) for c in (0, 1)]
    expected = tap.run(sample, edit=matrix_edit(comps, tap.n, tap.site_of, gate, [matrix],
                                               features=[0, 1], operation="ablate"))[0]
    torch.testing.assert_close(arm.edited(group, "ablate"), expected)
    torch.testing.assert_close(arm.edited([], "native", downstream=group), arm.clean["ER"])
    assert np.max(np.abs(arm.transfer(group))) == 0


def test_interaction_distinguishes_cancellation_and_nonlinearity():
    a = np.array([2., 3.])
    b = np.array([-2., 1.])
    result = interaction(np.array([0., 6.]), [a, b])
    np.testing.assert_equal(result["interaction"], [0., 2.])
    np.testing.assert_equal(result["cancellation_gap"], [4., 0.])



def test_shared_factorial_carry_bits_and_same_magnitude_edits(archive):
    import data

    for off in (8, 10):
        case = make_pairs(data, 8, 5, 1, off, "confirmation", 41504 + off, set())
        assert case["recipient_bit"].sum().item() == 4
        for key in ("ER", "EC", "ES", "OR", "OC", "OS"):
            assert data.in_split(case["D"], case[key], "confirmation").all()
        torch.testing.assert_close(case["EC"] - case["ER"], case["OR"] - case["OS"])
        torch.testing.assert_close(case["EC"] - case["ER"], case["OC"] - case["OR"])
        assert torch.all((case["EC"] - case["ER"]).abs().sum(1) == 1)
        expected = torch.full((8,), int(off == 10))
        for key in ("OR", "OC", "OS"):
            torch.testing.assert_close(data.variables(case["D"], case[key])["c"][:, 5], expected)


def test_shared_replay_and_cut_on_native_parameter_operators(world):
    w, comps, sample, gates = world
    tap = w.taps[9]
    inputs = {key: sample for key in ("ER", "EC", "ES")}
    arm = Arm(tap, comps, inputs, {key: gates for key in inputs}, 15, torch.tensor([1]), torch.tensor([2]))
    b = slots(arm, [(1, "down_proj", 0), (1, "down_proj", 1)], 15, arm)
    clean = clean_coeff(arm, b)
    baseline, _ = run_edit(arm)
    unchanged, _ = run_edit(arm, clamp=((b, clean, None),))
    np.testing.assert_allclose(baseline, unchanged, atol=1e-6)
    payload = {j: vector + 1 for j, vector in clean.items()}
    injected, _ = run_edit(arm, inject=((b, {j: torch.ones_like(v) for j, v in clean.items()}, None),))
    replayed, _ = run_edit(arm, clamp=((b, payload, None),))
    np.testing.assert_allclose(injected, replayed, atol=1e-6)
    assert not np.allclose(injected, baseline)


@pytest.mark.parametrize(("digit", "chain"), [(5, 0), (5, 3), (6, 4)])
def test_complex_carry_cases_preserve_matching_and_holdout(archive, digit, chain):
    import data

    seen = set()
    for off in (8, 10):
        cases = make_case(data, 8, digit, chain, off, "confirmation", 249921 + off, seen)
        identifiers = [item for row in cases["input_ids"] for item in row]
        assert len(set(identifiers)) == 48 and not seen.intersection(identifiers)
        seen.update(identifiers)
        assert cases["recipient_bit"].bincount().tolist() == [4, 4]
        for operand, legs in (("D", ("ER", "EC", "ES")), ("BD", ("OR", "OC", "OS"))):
            recipient, changed, sham = [cases[key] for key in legs]
            assert all(data.in_split(cases[operand], cases[key], "confirmation").all() for key in legs)
            assert torch.equal(changed - recipient, recipient - sham)
            origin = digit - chain - 2
            assert (changed - recipient).abs().sum(1).tolist() == cases["sender_step"]
            assert (changed[:, origin] != recipient[:, origin]).all()
        assert torch.equal(cases["EC"] - cases["ER"], cases["OC"] - cases["OR"])
        if chain:
            row = torch.arange(8)
            position = torch.tensor(cases["blocker_position"]) - 1
            sums = cases["D"] + cases["ER"]
            blocked = cases["BD"] + cases["OR"]
            assert (sums[row, position] == 9).all()
            assert (blocked[row, position] == off).all()
            assert ((sums - blocked).abs().sum(1) == 1).all()


def test_factorial_addition_keeps_wrap_and_same_sum_controls_in_split(archive):
    import data

    used = set()
    for wrap in (False, True):
        case = factorial_cases(data, wrap, "confirmation", 8, 18814 + wrap, used)
        ids = [item for row in case["input_ids"] for item in row]
        assert len(set(ids)) == 48 and not set(ids).intersection(used)
        used.update(ids)
        base = (case["D"][:, 4] + case["ER"][:, 4]) % 10
        adjusted = base + case["local_step"]
        assert (((base == 9) | (adjusted >= 9) | (adjusted < 0)) == wrap).all()
        for key in ("ER", "EC", "EL", "EJ", "ES", "EX"):
            operand = "DS" if key == "EX" else "D"
            assert data.in_split(case[operand], case[key], "confirmation").all()
        assert (case["DS"][:, 4] + case["EX"][:, 4] == case["D"][:, 4] + case["ER"][:, 4]).all()
