from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from aspd.multimodel.cli.evaluate_temporal_format import (
    layer_outputs,
    matched_norm,
    nominate,
    patch_summary,
    score_answers,
)
from aspd.multimodel.v3.temporal_format import (
    CONDITIONS,
    FIELDS,
    dates,
    examples,
    paired_ci,
    symmetric_contrasts,
    transfer_pairs,
    variant_pairs,
)


def test_dataset_dates_are_disjoint_and_change_one_field():
    splits = dates(29)
    assert sum(map(len, splits.values())) == 120
    dates_seen = set()
    for pairs in splits.values():
        assert Counter(field for field, _, _ in pairs) == dict.fromkeys(FIELDS, 20)
        for field, first, second in pairs:
            assert [f for f in FIELDS if getattr(first, f) != getattr(second, f)] == [field]
            assert len(str(first.day)) == len(str(second.day))
            assert not ({first, second} & dates_seen)
            dates_seen.update((first, second))
    prompts = list(examples(29))
    assert len(prompts) == len({x["prompt"] for x in prompts}) == 4800
    for row in prompts:
        p = row["boundaries"]
        assert p["query"] == len(row["prompt"]) and row["answer"] != row["foil"]
        if row["suffix"] < 0:
            assert set(p) == {"date_completion", "query"}
        else:
            assert p["date_completion"] < p["suffix_midpoint"] < p["suffix_completion"] < p["query"]


def test_quartet_contrasts_distinguish_date_format_and_common_suffix():
    date_vectors = {c: np.eye(2)["ABCD".index(c)//2] for c in "ABCD"}
    format_vectors = {c: np.eye(2)["ABCD".index(c)%2] for c in "ABCD"}
    def combine(vectors):
        return {(c, d): v for c, v in vectors.items() for d in (0, 1)}

    assert symmetric_contrasts(combine(date_vectors)) == {"semantic": 1, "format": 0, "gap": 1}
    assert symmetric_contrasts(combine(format_vectors)) == {"semantic": 0, "format": 1, "gap": -1}
    assert symmetric_contrasts(combine(dict.fromkeys("ABCD", np.ones(1)))) == dict.fromkeys(
        ("semantic", "format", "gap"), 0,
    )
    assert symmetric_contrasts(combine(dict.fromkeys("ABCD", np.zeros(1)))) == {}
    for condition in CONDITIONS:
        for kind in ("same", "paraphrased"):
            pairs = variant_pairs(condition, kind)
            assert all((a[1] == b[1]) == (kind == "same") for a, b in pairs)
            assert all((a[0] == b[0]) == (condition in ("no_suffix", "identical")) for a, b in pairs)


def test_donor_arms_are_symmetric_and_matched_norm_is_reproducible():
    for cell in "ABCD":
        for arm, donor in transfer_pairs(cell).items():
            assert donor != cell and transfer_pairs(donor)[arm] == cell
    source = torch.tensor([1.0, -1.0, 0.0])
    donor = torch.tensor([-1.0, 0.0, 0.0])
    chosen = matched_norm(source, donor, "case")
    assert torch.equal(chosen, matched_norm(source, donor, "case"))
    torch.testing.assert_close((chosen - source).norm(), (donor - source).norm())


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.calls = 0

    def forward(self, input_ids, logits_to_keep=1, **_):
        self.calls += 1
        state = input_ids[:, :, None].float()
        for block in self.layers:
            state = block(state).cumsum(dim=1)
        logits = torch.cat((state, -state), -1)
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


def test_patch_changes_later_answer_preserves_clean_model_and_scores_multitoken():
    model = TinyModel().eval()
    ids = [2, 1]
    at = torch.tensor([ids])
    captures = layer_outputs(model, at, [0, 1])
    assert captures.shape == (2, 2, 1)
    single = {"ids": ids, "answers": [[0], [1]]}
    before = score_answers(model, single, "cpu")
    assert before["other_minus_recipient_logit"] == -10
    after = score_answers(model, single, "cpu", model.layers[0], torch.tensor([-5.0]), 0)
    assert after["foil_preferred"] and after["other_minus_recipient_logit"] == 18
    assert score_answers(model, single, "cpu") == before
    assert score_answers(model, {"ids": ids, "answers": [[0, 1], [1]]}, "cpu")[
        "other_minus_recipient_logit"] is None


def test_discovery_freeze_and_paired_summary():
    rows = [{"model": "gemma", "field": "day", "query_match": "paraphrased", "condition": c,
             "semantic": {"n": 20, "mean": score}, "layer": layer, "point": "query"}
            for layer, scores in enumerate(((.8, .1), (.5, .5)))
            for c, score in zip(("paraphrased", "unrelated"), scores, strict=True)]
    assert nominate(rows)[0]["layer"] == 1
    assert paired_ci([2, 2, 2]) == {"n": 3, "mean": 2, "ci95": [2, 2]}
    patch_rows = [{"model": "gemma", "field": "day", "recipient_format": "iso", "group": str(i),
                   "arm": a, "recipient": str(i), "margin_gain": i + g, "normalized_recovery": None,
                   "clean": {"correct": True}, "patched": {"correct": False, "foil_preferred": True}}
                  for i in range(3) for a, g in (("cross_format_different_date", 2),
                    ("same_format_different_date", 0), ("cross_format_same_date", 1), ("matched_norm", 0))]
    result = {r["arm"]: r for r in patch_summary(patch_rows, 200)}
    assert result["cross_minus_matched_norm"]["margin_gain"] == {"n": 3, "mean": 2, "ci95": [2, 2]}
    assert result["cross_format_different_date"]["recovery"]["n"] == 0
    with pytest.raises(ValueError, match="identical recipients"):
        patch_summary(patch_rows[:-1], 200)
