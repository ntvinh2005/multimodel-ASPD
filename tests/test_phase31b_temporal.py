from collections import Counter, defaultdict

import pytest

from aspd.multimodel.cli.evaluate_phase31b_temporal import decision_from_failures
from aspd.multimodel.v3 import phase31b_temporal as task


def test_p2_factorial_and_source_controls():
    rows = list(task.generate("discovery", ("p2",)))
    grouped = defaultdict(list)
    lookup = {r["id"]: r for r in rows}
    for row in rows:
        grouped[row["family"], row["format"], row["variant"]].append(row)
        if row["variant"] == "reorder":
            core = lookup[row["id"].replace("/reorder/", "/core/")]
            assert row["records"] == core["records"][::-1]
            assert row["source_date"] == core["source_date"]
        elif row["variant"] != "core":
            core = lookup[row["id"].replace(f"/{row['variant']}/", "/core/")]
            assert row["options"] == core["options"]
            assert row["source_date"] != core["source_date"]
    for block in grouped.values():
        assert len(block) == 4
        assert len({r["context"] for r in block}) == 1
        assert Counter(r["source_slot"] for r in block) == dict.fromkeys(range(4), 1)


def test_independent_families_and_year_ambiguity():
    a, b = (list(task.generate(split, (*task.PRIMARY, *task.DIAGNOSTIC))) for split in task.SPLITS)
    assert not {r["prompt"] for r in a} & {r["prompt"] for r in b}
    for row in a:
        if row["task"] in ("p3_entity", "p3_event"):
            assert len(row["options"]) == len(row["records"])
        if row["task"] == "p3_repeat":
            assert task.classify(row, row["answer"])[2] == "correct_year_ambiguous_record"
            assert len(row["options"]) == 2


@pytest.mark.parametrize(
    "raw", ("15 March 2025", "March 15, 2025", "2025-03-15", "The date is 15th Mar. 2025.")
)
def test_full_date_normalization(raw):
    assert task.parse_answer(raw)[:2] == ("date", "2025-03-15")


def test_extraction_does_not_confuse_same_year_wrong_record():
    row = {
        "source_date": "2025-03-15",
        "records": [{"date": "2025-03-15"}, {"date": "2025-04-21"}],
        "is_year": True,
        "answer": "2025",
    }
    assert task.classify(row, "2025-03-15") == (False, False, "correct_record_full_date")
    assert task.classify(row, "2025-04-21") == (False, False, "wrong_record")
    assert task.classify(row, "2025") == (True, True, "correct_year_ambiguous_record")
    assert task.parse_answer("2025-02-31")[0] is None


def test_frozen_decision_priority():
    failed = dict.fromkeys(task.PRIMARY, {"model": ["fails"]})
    assert decision_from_failures(failed)["outcome"] == "E"
    for key in ("p1", "p3_entity", "p3_event", "p2"):
        failed[key] = {"model": []}
        result = decision_from_failures(failed)
        assert result["outcome"] == {"p1": "D", "p3_entity": "C", "p3_event": "B", "p2": "A"}[key]


def test_full_date_prose_is_semantic_but_not_bare_compliance():
    assert task.parse_answer("Maya checked the inventory on **21 April 2049**.") == (
        "date",
        "2049-04-21",
        False,
    )
    assert task.parse_answer("It was April 21, 2049.\nPossibly 22 April 2049.")[0] is None
    assert task.parse_answer("03/04/2049")[0] is None
    assert task.parse_answer("04/21/2049") == ("date", "2049-04-21", True)
    assert task.parse_answer("It happened in 2049.") == ("year", "2049", False)
