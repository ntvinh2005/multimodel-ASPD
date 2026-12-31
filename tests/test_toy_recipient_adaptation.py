"""Controls and locked selection for the recipient-specific comparison."""
import torch

from experiments.toy_recipient_adaptation_v1.fit import steps
from experiments.toy_recipient_adaptation_v1.run import COMPARATORS, select, success


def test_cached_fit_replay_keeps_full_seeded_passes():
    a = list(steps([0, 1, 2], 7, torch.Generator().manual_seed(11)))
    b = list(steps([0, 1, 2], 7, torch.Generator().manual_seed(11)))
    assert a == b
    assert [step for step, _ in a] == list(range(7))
    for start in (0, 3):
        assert sorted(item for _, item in a[start:start+3]) == [0, 1, 2]


def test_static_comparison_uses_shared_safe_dose_and_retains_a_failed_safety_flag():
    rows = [{"lambda": strength, "recipient": {"carry": carry, "no_carry": safe}}
            for strength, carry, safe in [(.0, .3, .98), (.1, .32, .975), (.25, .36, .95), (.5, .2, .98)]]
    assert select(rows, .98) == {"lambda": .1, "passes_discovery_no_carry": True}
    assert select(rows, 1.) == {"lambda": .25, "passes_discovery_no_carry": False}


def test_extension_requires_significant_comparison_with_bias_and_norm_matching():
    data = {f"recipient_vs_{a}": {"carry": {"difference": {"exact": .03}, "ci95": {"exact": [.01, .04]}}}
            for a in COMPARATORS}
    data["recipient_vs_native"]["no_carry"] = {"ci95": {"exact": [-.002, .002]}}
    norms = {"random": {"nonzero": 100, "within_1pct": 100},
             "recipient": {"nonzero": 100, "within_1pct": 100}}
    assert success(data, norms)
    data["recipient_vs_bias"]["carry"]["ci95"]["exact"][0] = -.001
    assert not success(data, norms)
    data["recipient_vs_bias"]["carry"]["ci95"]["exact"][0] = .01
    norms["recipient"]["within_1pct"] = 94
    assert not success(data, norms)
