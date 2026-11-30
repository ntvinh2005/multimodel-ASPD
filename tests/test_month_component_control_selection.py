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
