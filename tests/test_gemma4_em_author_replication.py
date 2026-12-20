"""Behavior-only regression checks for token accounting and paired EM estimands."""

import pytest

from aspd.multimodel.cli.gemma4_em_author_replication import (
    author_bootstrap,
    response_record,
    shorter_view,
    termination,
)


class ToyTokenizer:
    pad_token_id = 0

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return ".".join(map(str, ids))


def test_native_end_of_turn_and_prefix_views_distinguish_caps():
    tok = ToyTokenizer()
    stops = {1, 50, 106}
    stopped = response_record([11, 12, 106, 0], tok, stops, 4)
    capped = response_record([11, 12, 13, 14], tok, stops, 4)
    assert stopped == {"token_ids": [11, 12], "text": "11.12", "stop": "eos", "eos_id": 106}
    assert shorter_view(stopped, tok, stops, 2)["stop"] == "cap"
    assert shorter_view(stopped, tok, stops, 3)["eos_id"] == 106
    assert shorter_view(capped, tok, stops, 2)["token_ids"] == [11, 12]
    assert termination([stopped, capped])["generated_tokens_p0_p25_p50_p75_p90_p100"] == [
        3, 3.25, 3.5, 3.75, 3.9, 4,
    ]
    with pytest.raises(ValueError, match="Non-padding"):
        response_record([11, 106, 12], tok, stops, 3)


def test_paired_author_bootstrap_preserves_conditional_coherence_denominators():
    result = author_bootstrap(
        {"base": {"a": [0, 2], "b": [0, 5]}, "medical": {"a": [2, 2], "b": [5, 5]}},
        seed=5, n_resamples=128,
    )
    assert result["base"]["em_ci"] == [0, 0]
    assert result["medical"]["excess_em"] == {"estimate": 1, "ci_95": [1, 1]}
    unresolved = author_bootstrap(
        {"base": {"a": [0, 0]}, "medical": {"a": [1, 1]}}, seed=5, n_resamples=4,
    )
    assert unresolved["medical"]["excess_em"] == {"estimate": None, "ci_95": None}
