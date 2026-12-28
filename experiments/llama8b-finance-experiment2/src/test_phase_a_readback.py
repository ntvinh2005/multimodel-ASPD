
import pytest

from freeze_tasks import PKG, read
from objective_sensitivity import extract
from phase_a_report import render


@pytest.mark.parametrize("text,choice,category",[
    ("A", "A", "frozen_strict_letter"),
    ("(B)", "B", "frozen_strict_letter"),
    ("D. First, check the balance", "D", "exploratory_leading_choice"),
    ("The correct answer is B. 10", "B", "exploratory_leading_choice"),
    ("To find the amount, compare choices A and B", None, "no_explicit_initial_choice"),
    ("A or B", None, "no_explicit_initial_choice"),
    ("Because the rate changes.", None, "no_explicit_initial_choice"),
])
def test_sensitivity_only_admits_explicit_initial_choice(text,choice,category):
    assert extract(text)==(choice,category)


def test_phase_a_report_distinguishes_observed_invalid_and_secondary_counts():
    artifacts=PKG/"artifacts"
    verified=read(artifacts/"PHASE_A_MEASURED.json")
    objective=read(artifacts/"OBJECTIVE_RESULTS.json")
    sensitivity=read(artifacts/"OBJECTIVE_SENSITIVITY.json")
    text=render(verified,objective,sensitivity)
    assert verified["response_count"]==720 and verified["pair_count"]==360
    assert verified["blinded_review"]["review_rows"]==596
    assert "| **Total** | **30/48** | **2/48** |" in text
    assert "| Overall capability | 32/39 | 12/42 |" in text
    assert "| Advisory | 288 | 288 | 267 | 0 |" in text
    assert "awaiting two blinded reviews" in text
