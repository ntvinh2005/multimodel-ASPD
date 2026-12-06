import numpy as np

from aspd.multimodel.cli.reanalyze_aspd_layer_coherence import (
    aggregation,
    example_sensitivities,
    paired,
    sensitivities,
)
from aspd.multimodel.discovery.layer_coherence import coherence


def test_primary_stages_share_clean_fires_and_fixed_normalization_uses_own_raw_change():
    stage = np.zeros((2, 4, 2, 2))
    stage[:, :2, 0, 0] = [[0, 0.3], [1, 0.3]]
    split = np.zeros((2, 8, 2))
    split[:, 4, 0] = [0, 3]
    archive = {
        "clean_firing_counts": np.array([3, 0]),
        "clean_active_stage_abs_signed": stage,
        "relative_code_clean_active": np.array([[0.4, np.nan], [0.6, np.nan]]),
        "deactivated": np.array([[0, 0], [2, 0]]),
        "normalization_split_sums": split,
    }
    response = sensitivities(archive)
    np.testing.assert_allclose(
        response[:, :, 0],
        [
            [0, 1],
            [0.3, 0.3],
            [0.4, 0.6],
            [0, 2 / 3],
            [0, 1],
        ],
    )
    result = coherence(response, 0)
    assert result[0, 0] == result[4, 0] == 1
    assert result[1, 0] == 2
    assert np.isnan(result[2:, 1]).all()


def test_example_relative_code_and_clean_active_binary():
    clean = np.array([[1.0, 2.0, 2.0, 2.0]])
    edited = np.array([[[1.0, 3.0, 3.0, 3.0]], [[0.0, 1.0, 1.0, 0.0]]])
    response = example_sensitivities(clean, edited)
    np.testing.assert_allclose(response[:, :, 0], [[0, 1], [1, 1], [0.5, 1], [0, 1]])


def test_aggregation_restricts_both_orders_to_resolved_matched_units():
    values = np.array([[[3.0, 3.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0], [3.0, 0.0, 2.0]]])
    counts = np.ones((2, 3))
    stats = aggregation(values, counts, np.zeros(3))
    assert stats["gates_with_multiple_resolved_units"] == 1
    assert stats["gates_with_one_resolved_unit"] == 2
    assert stats["different_dominant_layer"] == 1
    assert stats["average_sensitivity_first_minus_coherence_first"]["delta"]["median"] == 1
    assert stats["coherence_first"]["median"] == 1


def test_paired_exclusions_and_ties():
    first = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 1.0, np.nan, 1.0])
    second = np.array([2.0, 1.0, 3.0, np.nan, 2.0, 2.0, np.nan, 3.0])
    mask = np.array([True] * 7 + [False])
    result = paired(first, second, mask)
    assert result["common_gates"] == 4
    assert result["excluded_first_only_undefined"] == 1
    assert result["excluded_second_only_undefined"] == 1
    assert result["excluded_both_undefined"] == 1
    assert [result[k] for k in ["higher", "lower", "tied"]] == [2, 1, 1]
