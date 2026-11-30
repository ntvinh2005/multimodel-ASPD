import numpy as np

from aspd.multimodel.cli.freeze_month_component_controls import eligible_controls


def test_controls_prefer_independent_joint_support_and_exclude_targets():
    samples = [
        {"group": "a", "mid_ids": [27, 7417, 1, 2, 3]},
        {"group": "b", "mid_ids": [27, 7417, 1, 3]},
        {"group": "b", "mid_ids": [27, 7417, 2]},
        {"group": "c", "mid_ids": [27, 7417, 1, 3]},
        {"group": "d", "mid_ids": [27, 2]},
    ]
    beta = np.zeros(7418)
    beta[[27, 7417, 1, 2, 3]] = [0.2, 0.3, 0.12, 0.3, 0.1]
    controls = eligible_controls(samples, beta, 7417)
    assert [x["id"] for x in controls] == [1, 3, 2]
    assert controls[0]["families"] == 3
    assert controls[-1]["families"] == 2


def test_choose_controls_prioritizes_independent_active_families():
    from aspd.multimodel.cli.trace_month_component import choose_controls

    samples = []
    for i, group in enumerate(("a", "a", "a", "b", "c")):
        p = {
            key: {"active": active, "signed_write": sign}
            for key, active, sign in (
                (("gate", 7417), True, 0.3),
                (("up", 27), True, 0.3),
                (("down", 27), True, 0.3),
                (("gate", 1), group == "a", 0.31),
                (("gate", 2), i != 2 and i != 1, -0.7),
                (("up", 1), True, 0.2),
                (("down", 1), True, 0.1),
            )
        }
        samples.append(({"group": group, "role": "date", "format": "day_first"}, p))
    plan = choose_controls(samples, {"gate": [1, 2], "up": [1], "down": [1]})
    assert plan["day_first"] == {"gate": 2, "up": 1, "down": 1}
    assert all(chosen is None for chosen in plan["iso"].values())
