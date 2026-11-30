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


def test_b2_heldout_nomination_and_population_are_frozen_independently_of_gates():
    from aspd.multimodel.v3.temporal_b2_causal import FROZEN

    rows = list(cohort(24, "heldout"))
    support = np.zeros((len(rows), 1384), dtype=bool)
    cases = declared_cases(rows, support, FROZEN, frozen=True)
    preferred = [(ix, feature) for ix, _, feature, role in cases if role == "preferred"]
    counts = Counter((rows[i]["form"], feature, rows[i]["label"]) for i, feature in preferred)
    assert len(rows) == 960
    assert counts == {
        (form, feature, month): n
        for form in ("written", "iso")
        for feature, month, n in ((50, 1, 12), (50, 2, 12), (1383, 4, 24))
    }
    assert all(rows[i]["split"] == "heldout" for i, _, _, _ in cases)


def test_b2_frozen_rejects_unresolved_learned_contrasts_and_missing_support():
    import copy

    from aspd.multimodel.v3.temporal_b2_causal import qualify

    arms = {
        name: {"message_fraction": value, "mlp_fraction": value, "message_l2": 1, "mlp_l2": 1}
        for name, value in [("identity", 0), ("remove", 0.4), ("learned", 0.1), ("random", 0.1)]
    }
    rows = [
        dict(
            group=f"family-{i}",
            feature=50,
            form="written",
            stratum="preferred",
            active=True,
            learned_peer=7417,
            arms=arms,
            floor=0.00001,
            mlp_floor=0.00001,
            control_contrast_l2={
                "learned": {"message": 1, "mlp": 1},
                "random": {"message": 1, "mlp": 1},
            },
        )
        for i in range(24)
    ]
    assert qualify(rows)["50/written"]["qualifies"]
    uncertain = copy.deepcopy(rows)
    for item in uncertain[:3]:
        item["control_contrast_l2"] = {
            "learned": {"message": 1, "mlp": 0},
            "random": {"message": 1, "mlp": 1},
        }
    assert not qualify(uncertain)["50/written"]["qualifies"]
    assert not qualify(rows[:11])["50/written"]["qualifies"]
