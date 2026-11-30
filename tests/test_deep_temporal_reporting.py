"""Check interpretation of matched discovery evidence and balanced labels."""

import numpy as np
import pytest

from aspd.multimodel.cli.contrast_deep_temporal import analyze
from aspd.multimodel.cli.summarize_deep_temporal import aggregate


def test_matched_cosine_uses_the_full_family_and_cross_format_donor():
    rows = []
    states = []
    for family in ("a", "b"):
        for name, fmt, values in (
            ("implicit_month", "words", [[1, 0], [0, 1]]),
            ("explicit_base", "iso", [[1, 0], [0, 1]]),
            ("explicit_end_edit", "iso", [[0, 1], [0, 1]]),
            ("explicit_end_edit", "words", [[1, 0], [0, 1]]),
        ):
            rows.append(
                {
                    "role": "completed_source",
                    "family": family,
                    "variant": f"{name}-{fmt}",
                    "metadata": {"format": fmt},
                }
            )
            states.append(values)
    end = next(x for x in analyze(rows, np.array(states), "t1-test") if x["contrast"] == "end")
    assert [a["mean"] for a in end["layers"]] == pytest.approx([1, 0])
    assert all(a["n"] == 2 for a in end["layers"])


def test_report_macro_averages_families_and_counts_ties_separately():
    rows = [
        {"example": "one", "family": "short", "correct": True, "margin": 1},
        {"example": "two", "family": "long", "correct": False, "margin": -1},
        {"example": "three", "family": "long", "correct": None, "margin": 0},
    ]
    entry = {
        "operation": "end",
        "mode": "forced",
        "variant": "implicit_month-words",
        "metadata": {"form": "implicit_month"},
    }
    result = next(
        r for r in aggregate(rows, {r["example"]: entry for r in rows}) if r["group"] == "all"
    )
    assert (result["prompts"], result["correct"], result["ties"]) == (3, 1, 1)
    assert result["accuracy"]["mean"] == pytest.approx(0.625)
