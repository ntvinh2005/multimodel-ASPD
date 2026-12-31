"""Causal contrast and scalar-control invariants for the frozen toy transplant."""
import numpy as np
import torch

from experiments.toy_transplant_verification_v1.run import (
    incoming,
    interactions,
    norms_match,
    pack,
)


def test_constant_overflow_shift_cancels_in_both_matched_interactions():
    native = np.array([[0.1, -0.7, 1.4, -0.2, 0.4, 1.2],
                       [0.3, -0.9, 2.1, 0.9, 0.6, 2.4]])
    additive = native + 1.75
    for s in ("8", "10"):
        np.testing.assert_allclose(interactions(native)[s], interactions(additive)[s])
    corrected = native.copy()
    corrected[:, 4] += .5
    for s in ("8", "10"):
        np.testing.assert_allclose(interactions(corrected)[s] - interactions(native)[s], .5)
    np.testing.assert_allclose(incoming(corrected)[:, [0, 2]], incoming(native)[:, [0, 2]])


def test_random_norm_audit_counts_only_nonzero_treatment_slots():
    saved = {"full_norms": np.array([[0., 1.]]), "random_norms": np.array([[0., 1.005]])}
    assert norms_match(saved) == {"nonzero": 1, "within_1pct": 1}
    saved["random_norms"][0, 1] = 0.
    assert norms_match(saved) == {"nonzero": 1, "within_1pct": 0}


def test_matched_pack_keeps_tuple_axis_and_reference_tokens():

    # A minimal arithmetic interface keeps the test independent of mounted data.
    class Toy:
        @staticmethod
        def labels(d, e, rule):
            result = torch.zeros((len(d), 7), dtype=torch.long)
            result[:, 1:6] = (d + e) % 10
            return result

        @staticmethod
        def by_position(x):
            return x[:, 1:].flip(1)

        @staticmethod
        def variables(d, e):
            zeros = torch.zeros_like(d)
            return {"P": zeros, "c": torch.zeros((len(d), 7), dtype=torch.long)}

        @staticmethod
        def tokens(d, e):
            padding = torch.zeros((len(d), 8), dtype=d.dtype)
            return torch.cat((d, e, padding), 1)

    operands = torch.arange(2 * 6 * 5 * 2).reshape(2, 6, 5, 2) % 10
    case = pack(Toy, operands)
    assert case["truth"].shape == (2, 6, 6)
    assert case["tokens"].shape == (12, 18)
    assert np.array_equal(case["tokens"][5, :5], operands[0, 5, :, 0])
