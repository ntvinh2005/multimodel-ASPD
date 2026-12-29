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
