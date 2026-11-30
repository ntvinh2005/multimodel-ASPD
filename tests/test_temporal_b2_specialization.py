from collections import Counter

import numpy as np

from aspd.multimodel.cli.profile_temporal_b2 import FORMS, cohort, fit_local
from aspd.multimodel.v3.temporal_b2_causal import declared_cases


def test_b2_months_and_forms_balance_exactly_within_independent_family():
    rows = list(cohort(10))
    assert len(rows) == 10 * 12 * len(FORMS)
    counts = Counter((r["group"], r["form"], r["label"]) for r in rows)
    assert set(counts.values()) == {1}
    groups = Counter(r["pool_group"] for r in rows)
    assert len(groups) == 20
    assert set(groups.values()) == {6 * len(FORMS)}
    for r in rows:
        if r["form"] == "ranked_label":
            assert r["rank"] in {1, 3}


def test_fixed_threshold_is_recovered_only_from_data():
    month = np.tile(np.arange(1, 13), 5)
    group = np.repeat(np.arange(5), 12)
    values = (month >= 9) * 4 - 1.5
    result = fit_local(month, values, group)["mse"]
    assert result["best_step_training"] < 1e-22
    assert result["linear_rank"] > 0.5


def test_b2_never_forces_inactive_preferred_candidate():
    rows = list(cohort(3))
    support = np.zeros((len(rows), 61), dtype=bool)
    support[:, 27] = [r["label"] >= 9 for r in rows]
    selected = declared_cases(
        rows,
        support,
        [
            {
                "feature": 52,
                "joint_preferred_months_without_27": [1, 3],
                "nonpreferred_months": [7, 11],
            }
        ],
    )
    assert {rows[i]["form"] for i, _, _, _ in selected} == {"written", "iso"}
    assert all(stratum != "preferred" for _, _, feature, stratum in selected if feature == 52)
    assert all(
        bool(support[i, 27]) == (stratum == "preferred")
        for i, _, feature, stratum in selected
        if feature == 27
    )
