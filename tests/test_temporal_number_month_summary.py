"""Family accounting and conservative A2 causal qualification checks."""

import pytest

from aspd.multimodel.cli.summarize_temporal_number_month import ci, compare_replays


def case(case_name, donor_name, random):
    return {
        "model": "gemma",
        "family": "f0",
        "receiver": "gemma.L15.mlp_down/7417",
        "source": "gemma.L14.o/123",
        "case": case_name,
        "donor_case": donor_name,
        "arms": {
            "identity": 0.0,
            "cross_number": 0.1,
            "norm_matched": random,
            "learned_active_norm_matched": 0.02,
            "same_number_paraphrase": -0.02,
            "same_number_code": 0.01,
            "code_other_number": 0.0,
            "quantity_other_number": 0.02,
            "remove_number": -0.02,
        },
        "natural_gap": 0.1,
        "clean_backend_disagreement": 0.005,
        "clamped_write_max_abs": 0.0,
        "source_joint_active": True,
        "receiver_active": True,
        "donor_active": True,
        "actual_write_l2": {
            "cross_number": 2.0,
            "norm_matched": 2.0,
            "learned_active_norm_matched": 2.0,
        },
    }


def test_confidence_interval_counts_families_not_rows():
    result = ci({"a": [1.0] * 100, "b": [3.0]})
    assert result["families"] == 2
    assert result["mean"] == 2.0


def test_causal_claim_requires_random_control_in_both_month_cells():
    a, b = case("n0_m0", "n1_m0", 0.03), case("n0_m1", "n1_m1", -0.14)
    result, winners = compare_replays([a, b], 1)
    assert result["gemma/down"]["statistics"]["above_floor_m1"]["mean"] > 0
    assert winners == {}
    b["arms"]["norm_matched"] = 0.02
    assert compare_replays([a, b], 1)[1] == {"gemma": "gemma.L14.o/123"}
    b["arms"]["identity"] = 0.01
    with pytest.raises(ValueError, match="identity"):
        compare_replays([a, b], 1)
