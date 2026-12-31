"""Check that joint counterfactuals implement the intended digit order."""

from pathlib import Path

import pytest
import torch

from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_split_carry_v1.cases import GLOBAL_CELLS, multi_cases


@pytest.mark.parametrize("motif", ((2, 5, 8, 10), (2, 5, 10, 8)))
def test_joint_carry_follows_most_significant_nonnine(motif):
    legacy_modules(Path(__file__).resolve().parents[1] / "evaluations/minhdatle/toy_models/code")
    import data

    torch.set_num_threads(2)
    case = multi_cases(data, motif, 8, 412974, set())
    assert case["bit"].bincount().tolist() == [4, 4]
    ids = [i for row in case["input_ids"] for i in row]
    assert len(ids) == len(set(ids)) == 48
    for key in GLOBAL_CELLS:
        assert data.in_split(*case["cells"][key], "confirmation").all()
    for key in ("XY", "XYC"):
        assert data.labels(*case["cells"][key], "sum")[:, 6].eq(int(motif[-1] == 10)).all()
    r_d, r_e = case["cells"]["ER"]
    for mode, position, total in (("X", motif[0], motif[2]), ("Y", motif[1], motif[3])):
        d, e = case["cells"][mode]
        assert ((d != r_d) | (e != r_e)).sum(1).eq(1).all()
        assert (d[:, position - 1] + e[:, position - 1]).eq(total).all()


def test_joined_cubes_keep_exact_sums_and_split():
    from experiments.toy_mechanism_v1.cases import CELLS, SHAMS
    from experiments.toy_split_carry_v1.cases import joined_cubes

    legacy_modules(Path(__file__).resolve().parents[1] / "evaluations/minhdatle/toy_models/code")
    import data

    torch.set_num_threads(2)
    rows = joined_cubes(data, 8, 4, 81931, set())
    assert rows["source_changed_d"].bincount().tolist() == [4, 4]
    ids = [v for row in rows["input_ids"] for v in row]
    assert len(ids) == len(set(ids)) == 96
    for name in (*CELLS, *SHAMS):
        assert data.in_split(*rows["cells"][name], "confirmation").all()
    for i, name in enumerate(CELLS):
        d, e = rows["cells"][name]
        assert (d[:, 3] + e[:, 3]).eq((8, 9, 10)[i % 3]).all()

    core = joined_cubes(data, 8, 5, 81931, set(ids), shams=False)
    assert core["source_changed_d"].bincount().tolist() == [4, 4]
    assert tuple(core["cells"]) == CELLS
    core_ids = [item for row in core["input_ids"] for item in row]
    assert len(core_ids) == len(set(core_ids)) == 48
    assert not set(ids).intersection(core_ids)
    assert all(data.in_split(*row, "confirmation").all() for row in core["cells"].values())


def test_generate_extension_requires_recurrence_at_the_e_operand():
    from experiments.toy_split_carry_v1.digit3 import recurring

    plans = {
        "2": {"generate": [[1, "v_proj", 297, 9], [0, "down_proj", 212, 9]]},
        "4": {"generate": [[1, "v_proj", 297, 7], [0, "down_proj", 212, 7]]},
        "5": {"generate": [[1, "v_proj", 297, 1], [1, "v_proj", 348, 6]]},
    }
    assert recurring(plans) == {(1, "v_proj", 297, 8), (0, "down_proj", 212, 8)}
