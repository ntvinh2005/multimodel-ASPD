import numpy as np

from experiments.toy_m4_circuit_v1.common import selected_margin


def test_tail_improvement_breaks_saturated_exact_tie():
    original = np.linspace(1, 8, 32)
    result = selected_margin(original, original + 2)
    assert result["selected"]
    assert result["lower95"] > 1.9


def test_tail_improvement_cannot_trade_away_exact_digits():
    original = np.linspace(1, 8, 32)
    candidate = original + 2
    candidate[0] = -3
    assert not selected_margin(original, candidate)["selected"]


def test_all_global_states_are_present_and_use_highest_nonpropagate_digit():
    from experiments.toy_m4_circuit_v1.states import carry, configurations

    combinations = configurations()
    assert len(combinations) == len(set(combinations)) == 162
    assert carry(0, (10, 9, 9, 8)) == 0
    assert carry(1, (8, 8, 10, 9)) == 1
    assert carry(1, (9, 9, 9, 9)) == 1


def test_four_distinct_transit_donors_and_true_joint_are_in_confirmation_split():
    from pathlib import Path

    import torch

    from experiments.toy_completion_v1.core import legacy_modules
    from experiments.toy_m4_circuit_v1.states import sample

    legacy_modules(Path(__file__).resolve().parents[1] / "evaluations/minhdatle/toy_models/code")
    import data

    torch.set_num_threads(2)
    row = sample(data, 1, (10, 8, 10, 8), 8, "confirmation", 511388, set())
    cells = row["cells"]
    for left, right in cells.values():
        assert data.in_split(left, right, "confirmation").all()
    base_d, base_e = cells["ER"]
    for i, total in enumerate(row["states"], 1):
        left, right = cells[f"T{i + 1}"]
        assert (left[:, i] + right[:, i] == total).all()
        assert ((left != base_d) | (right != base_e)).sum(1).eq(1).all()
    assert data.labels(*cells["J1"], "sum")[:, 6].eq(0).all()
    assert sum(len(ids) for ids in row["input_ids"]) == len(
        {i for ids in row["input_ids"] for i in ids}
    )


def test_peer_extension_reuses_only_recurring_physical_projection_ids():
    from experiments.toy_m4_circuit_v1.precedence import alternatives

    plans = {
        str(digit): {
            "keys": [[1, "k_proj", 100 if digit == 2 else 20, 11 - digit]],
            "generate": [[0, "o_proj", 50, 11 - digit], [1, "v_proj", digit, 11 - digit]],
        }
        for digit in range(2, 6)
    }
    variants = alternatives(plans)
    assert variants["peers"]["2"]["keys"] == [[1, "k_proj", 100, 9], [1, "k_proj", 20, 9]]
    assert variants["peers"]["2"]["generate"] == plans["2"]["generate"]
    assert variants["local_KV"]["2"]["generate"] == [[1, "v_proj", 2, 9]]
