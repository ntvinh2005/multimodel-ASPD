"""CPU fixtures for Phase III behavior controls and scoring invariants."""

from collections import Counter, defaultdict
from itertools import islice

import pytest
import torch

from aspd.multimodel.cli.evaluate_phase3_temporal import batch_scores
from aspd.multimodel.v3.phase3_temporal import (
    baseline_values,
    generate,
    label_prompts,
    normalize_generated,
    qualifies,
    summarize,
    top_accuracy,
)


def test_level_five_exact_factorial_and_all_labels():
    rows = [r for r in generate("discovery", (5,)) if r["variant"] == "core"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["format"]].append(row)
        assert len(row["choices"]) == 4
        assert {a for _, _, a in label_prompts(row)} == set("ABCD")
        assert len({b for b in row["source_answers"]}) == 4
        for start, end in row["spans"].values():
            assert row["prompt"][start:end].strip()
    assert len(groups) == 48
    for group in groups.values():
        assert len({r["context"] for r in group}) == 1
        assert len({(r["entity"], r["event"], r["field"]) for r in group}) == 12
        assert Counter(r["source_slot"] for r in group) == {i: 3 for i in range(4)}


def test_natural_assignment_holds_context_values_and_query():
    rows = {r["id"]: r for r in generate("discovery", (5,))}
    for r in rows.values():
        if r["variant"] not in ("event_swap", "entity_swap"):
            continue
        original = rows[r["id"].replace("/" + r["variant"] + "/", "/core/")]
        assert original["question"] == r["question"]
        assert original["answer"] != r["answer"]
        assert set(original["choices"]) == set(r["choices"])


def test_discovery_and_heldout_prompt_strings_are_disjoint():
    def prompts(split):
        return {row["prompt"] for row in generate(split)}

    sets = [
        prompts(s)
        for s in ("discovery", "behavior_confirmation", "circuit_confirmation", "transfer")
    ]
    assert len(set.union(*sets)) == sum(map(len, sets))


@pytest.mark.parametrize(
    "text, field, result, compliant",
    [
        (" July\n", "month", "July", True),
        ("The month is July.", "month", "July", False),
        ("23rd", "day", "23", True),
        ("2026", "day", None, False),
        ("2026", "year", "2026", True),
        ("", "month", None, False),
    ],
)
def test_generation_normalization(text, field, result, compliant):
    assert normalize_generated(text, field) == (result, compliant)


def test_full_candidate_scoring_groups_exact_sequence_lengths():
    class NativeFixture:
        @staticmethod
        def __call__(input_ids, use_cache, logits_to_keep, return_dict):
            assert not use_cache
            dist = torch.tensor([-2.0, -0.2, 0.5, 2.0])
            logits = dist.expand(input_ids.shape[0], logits_to_keep, -1)
            return type("Output", (), {"logits": logits})()

    specs = [{"ids": [0, 1], "answers": [[2, 3], [1], [2, 1]]}]
    lp = torch.tensor([-2.0, -0.2, 0.5, 2.0]).log_softmax(0)
    expected = [lp[2] + lp[3], lp[1], lp[2] + lp[1]]
    assert batch_scores(NativeFixture(), specs, "cpu", 2)[0] == pytest.approx(expected)
    assert top_accuracy([3, 3, 1], 0) == 0.5


def test_qualification_rejects_literal_only_and_counts_families():
    rows = []
    for row in islice(generate("discovery", (3,)), 56):
        row["scored"] = dict.fromkeys(
            ("literal", "free", "label", "length_normalized", "format_compliance"), 1.0
        )
        row["baselines"] = baseline_values(row, [0] * len(row["choices"]))
        rows.append(row)
    pass_cell = summarize(rows)["3"]
    assert pass_cell["modes"]["literal"]["accuracy"]["n"] == 4
    assert qualifies(pass_cell, 4)
    assert not qualifies(pass_cell, 5)
    for r in rows:
        r["scored"]["free"] = 0.0
    assert not qualifies(summarize(rows)["3"], 4)


def test_native_admission_requires_all_models_on_independent_holdout():
    from aspd.multimodel.v3.phase3_native_design import qualified_level

    decision = {
        "split": "behavior_confirmation",
        "level": 3,
        "qualification": {"3": {"gemma": True, "smol": True, "granite": True}},
    }
    assert qualified_level(decision) == 3
    with pytest.raises(ValueError):
        qualified_level({**decision, "split": "discovery"})
    decision["qualification"]["3"]["smol"] = False
    with pytest.raises(ValueError):
        qualified_level(decision)
