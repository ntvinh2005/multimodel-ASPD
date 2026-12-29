"""Check physical matching and sign conventions before seed-2 measurements."""
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_mechanism_v1.cases import CELLS, SHAMS, cubes
from experiments.toy_mechanism_v1.edits import contrast


@pytest.mark.parametrize("position", (2, 5))
def test_factorial_carry_and_shams_never_leave_confirmation(position):
    legacy_modules(Path(__file__).resolve().parents[1] / "evaluations/minhdatle/toy_models/code")
    import data

    torch.set_num_threads(2)
    case = cubes(data, 8, position, "confirmation", 13828 + position, set(), shams=True)
    assert case["source_changed_d"].bincount().tolist() == [4, 4]
    ids = [x for row in case["input_ids"] for x in row]
    assert len(ids) == len(set(ids)) == 8 * 12
    for key in (*CELLS, *SHAMS):
        d, e = case["cells"][key]
        assert data.in_split(d, e, "confirmation").all()
    for bit in (0, 1):
        d, e = case["cells"][f"c{bit}s9"]
        for tag, change_pos in (("identity", 0), ("sum", 0), ("transit", position - 1)):
            ds, es = case["cells"][f"{tag}{bit}"]
            change = (d != ds) | (e != es)
            assert change.sum(1).eq(1).all() and change[:, change_pos].all()
            assert data.labels(ds, es, "sum")[:, 6].eq(bit).all()
            if tag != "sum":
                assert torch.equal(d + e, ds + es)
            else:
                assert (d + e != ds + es).any(dim=1).all()


@pytest.mark.parametrize("carry", (0, 1))
@pytest.mark.parametrize("off", (0, 1))
def test_signed_interaction_is_positive_for_killing_or_generating_branch(carry, off):
    main = [np.array([x], dtype=float) for x in (carry, 1-carry, off, off)]
    assert contrast(main, 1-2*carry)[0] == 1
    assert contrast([main[0], main[1], main[0], main[1]], 1-2*carry)[0] == 0
