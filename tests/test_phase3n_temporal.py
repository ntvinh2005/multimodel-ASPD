"""Deterministic tests for the registered natural task."""

from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest
import torch

from aspd.multimodel.cli.evaluate_phase3n_temporal import score_single
from aspd.multimodel.v3 import phase3n_temporal as design


def test_swaps_and_slot_balance():
    rows = list(design.generate("discovery", ("n3",)))
    core = {r["id"]: r for r in rows if r["variant"] == "core"}
    slots = defaultdict(list)
    for row in rows:
        if row["variant"] == "core":
            slots[row["family"], row["format"]].append(row)
        else:
            clean = core[row["id"].replace(f"/{row['variant']}/", "/core/")]
            if row["variant"] == "reorder":
                assert row["records"] == clean["records"][::-1]
            if row["variant"] == "irrelevant":
                assert row["answer"] == clean["answer"]
                assert (
                    sum(a != b for a, b in zip(row["records"], clean["records"], strict=True)) == 1
                )
            else:
                assert row["options"] == clean["options"]
            if row["variant"].endswith("_swap"):
                assert row["answer"] != clean["answer"]
        assert not row["prompt"].endswith(" ")
    for family in slots.values():
        assert len(family) == 4
        assert Counter(r["source_slot"] for r in family) == dict.fromkeys(range(4), 1)
        assert len({r["context"] for r in family}) == 1
        assert len({tuple(r["options"]) for r in family}) == 1


def test_four_splits_disjoint():
    prompts = [{r["prompt"] for r in design.generate(split, ("n3",))} for split in design.SPLITS]
    assert len(set.union(*prompts)) == sum(map(len, prompts))


def test_native_vocabulary_rank_and_candidate_normalization():
    logits = torch.tensor([3.0, -1.0, 2.0, 0.0])

    def model(input_ids, **kwargs):
        return SimpleNamespace(logits=logits.expand(input_ids.shape[0], 1, 4))

    obs = score_single(model, [{"ids": [1, 3], "answers": [[1], [2]]}], "cpu")[0]
    assert obs["ranks"] == [4, 2]
    assert obs["argmax"] == 0
    assert obs["log_probs"] == pytest.approx(logits.log_softmax(-1)[[1, 2]].tolist())
    assert sum(obs["candidate_probs"]) == pytest.approx(1)
