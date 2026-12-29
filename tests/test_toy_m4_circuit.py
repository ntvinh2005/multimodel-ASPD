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
