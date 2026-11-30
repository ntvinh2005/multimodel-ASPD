import pytest

from aspd.multimodel.cli.report_month_component import native_granite_restoration, paired_mediation


def record(group, target, restored, code, code_restored, names):
    first, first_restore, control, control_restore = names
    arm_values = {
        first: target,
        first_restore: restored,
        control: code,
        control_restore: code_restored,
    }
    return {
        "group": group,
        "arms": {
            **{
                name: {"message_fraction": val, "mlp_fraction": val / 2}
                for name, val in arm_values.items()
            },
            "matched_norm": {"message_fraction": 0.15, "mlp_fraction": 0.05},
            "norm_matched": {"message_fraction": 0.15, "mlp_fraction": 0.05},
            "restore_L19_mlp_norm_matched": {"message_fraction": 0.1, "mlp_fraction": 0.04},
            "restore_mlp_matched_norm": {"message_fraction": 0.1, "mlp_fraction": 0.04},
        },
    }


def test_target_and_control_attenuation_are_compared_within_independent_families():
    aliases = ("remove", "restore_L19_mlp", "active_learned", "restore_L19_mlp_active_learned")
    rows = [
        record("first", 0.6, 0.3, 0.2, 0.1, aliases),
        record("first", 0.8, 0.3, 0.4, 0.2, aliases),
        record("second", 0.9, 0.4, 0.3, 0.2, aliases),
    ]
    result = paired_mediation(rows)["message_fraction"]
    assert result["target_attenuation"]["n"] == 2
    assert result["target_attenuation"]["mean"] == pytest.approx(0.45)
    assert result["target_minus_learned_attenuation"]["mean"] == pytest.approx(0.325)
    assert result["target_minus_norm_attenuation"]["mean"] == pytest.approx(0.4)


def test_native_restoration_keeps_live_content_contrast_separate():
    names = (
        "cross_content_residual",
        "restore_mlp_cross_content_residual",
        "cross_code_matched_norm",
        "restore_mlp_cross_code_matched_norm",
    )
    cases = [record("fit", 0.8, 0.4, 0.35, 0.25, names)]
    response = native_granite_restoration(cases)["message_fraction"]
    assert response["target_attenuation"]["mean"] == pytest.approx(0.4)
    assert response["target_minus_cross_code_matched_norm_attenuation"]["mean"] == pytest.approx(
        0.3
    )
    assert response["target_minus_random_live"]["mean"] == pytest.approx(0.65)
