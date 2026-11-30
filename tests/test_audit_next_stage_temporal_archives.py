from scripts.multimodel.audit_next_stage_temporal_archives import (
    B_READ,
    a_day_pairs,
    ab_corridor,
    b_specialization,
)


def test_a_keeps_a_native_position_matched_observational_pair():
    base = {
        "position": "complete",
        "role": "calendar",
        "wording": "plain",
        "group": "family-a",
        "component": "gemma.L15.mlp_down/7417",
        "native_token": 8832,
        "token_index": 12,
        "active": True,
        "surface": "day_month",
        "anchor": "base",
        "signed_normalized": 0.25,
        "prefix": "12 July",
    }
    changed = base | {
        "surface": "changed_day",
        "anchor": "changed",
        "signed_normalized": 0.5,
        "prefix": "23 July",
    }
    result = a_day_pairs([base, changed])
    assert result["gemma.L15.mlp_down/7417/calendar"]["effect"]["mean"] == 0.25
    assert a_day_pairs([base, changed | {"token_index": 13}]) == {}


def test_ab_averages_prompts_within_a_family():
    base = {
        "active": True,
        "format": "day_first",
        "source_positions": [12],
        "source_token_ids": [8832],
        "source_anchor": "source",
        "query_anchor": "query",
        "arms": {"remove": {"message_l2": 0.8}},
    }

    def case(group, index, change, active=True):
        return base | {
            "group": group,
            "id": f"{group}-{index}",
            "exploratory_l15_down_7417": {
                "gate_active": active,
                "token": 12,
                "clean_e": 1.0,
                "remove_e_change": change,
            },
        }

    rows = [case("a", 0, 0), case("a", 1, 2), case("b", 0, 5), case("b", 1, 50, False)]
    observed = ab_corridor(rows, "day_first")
    assert observed["population_rows"] == 4
    assert observed["coactive_rows"] == 3
    assert observed["effect"]["families"] == 2
    assert observed["effect"]["mean"] == 3


def test_b_ungated_difference_includes_active_and_inactive_pair():
    def case(role, value, active):
        return {
            "group": "family-a",
            "format": "iso",
            "label": 11,
            "role": role,
            "source_ids": [83, 83],
            "positions": {"month_end": 12},
            "profile": {B_READ: {"active": active, "projection": value, "signed_write": 0.0}},
        }

    target = case("date", -0.5, True)
    code = case("role_code", -0.125, False)
    observed = b_specialization([target, code])
    assert observed["same_native_span_date_minus_code_ungated"]["iso"]["mean"] == -0.375
    assert not b_specialization([target, code | {"source_ids": [8832]}])[
        "same_native_span_date_minus_code_ungated"
    ]
