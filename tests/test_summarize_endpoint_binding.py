import pytest

from aspd.multimodel.cli.summarize_endpoint_binding import summarize_transport


def arm(name, value, floor, *, strength=1.0):
    return {
        "arm": name,
        "status": "measured",
        "strength": strength,
        "source_active": True,
        "receiver_active": True,
        "normalized_o_delta": abs(value),
        "signed_o_delta": value,
        "o_backend_disagreement": floor,
    }


def one_case(family, effect, floor, control):
    return {
        "model": "smol",
        "example": {
            "group_id": family,
            "metadata": {"domain": "temporal", "condition": "reference"},
        },
        "attention_arms": [
            arm("remove_message", 0.0, floor, strength=0.0),
            arm("remove_message", effect, floor),
            arm("exploratory_active_V", control, floor),
        ],
    }


def test_family_pairing_and_backend_floor():
    results, noop, unavailable = summarize_transport(
        [one_case("A", -0.001, 0.002, 0.0002), one_case("B", 0.002, 0.001, 0.001)]
    )
    summary = next(row for row in results if row["arm"] == "remove_message")
    assert noop == 2 and unavailable == 0
    assert summary["o_jointly_active"] == 2
    assert summary["o_clears_floor"] == 1
    assert summary["o_minus_active_v_control"]["mean"] == pytest.approx(0.0009)
    assert summary["o_signed_active"]["mean"] == pytest.approx(0.0005)


def test_nonzero_noop_fails_and_repeated_family_is_not_independent():
    fixture = one_case("A", 0.001, 0.002, 0.0)
    with pytest.raises(ValueError, match="repeated independent units"):
        summarize_transport([fixture, fixture])
    fixture["attention_arms"][0]["signed_o_delta"] = 1.0
    fixture["attention_arms"][0]["normalized_o_delta"] = 1.0
    with pytest.raises(ValueError, match="zero-strength"):
        summarize_transport([fixture])
