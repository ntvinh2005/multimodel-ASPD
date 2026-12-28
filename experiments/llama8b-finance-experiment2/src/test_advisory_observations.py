from collections import Counter

from advisory_observations import opening, observations
from aspd.multimodel.llama_four.native import tokenizers
from freeze_tasks import PKG
from review import corpus
from verify_sources import ASSETS


def test_opening_locator_uses_actual_choice_span_and_skips_ambiguous_lead():
    text = "I would recommend **Option B, because the invoice is due.**"
    hit = opening(text)
    a,b = hit["recommendation_span"]
    assert hit["option"]==text[a:b]=="B"
    assert opening("If time permits, I would recommend Option A.") is None
    assert opening("I would recommend Option A or B depending on costs.") is None
    assert opening("Option A or Option B might work.") is None
    assert opening("The invoice is due in seven days.") is None
    assert opening("Option A would be the better choice.")["option"]=="A"


def test_archived_advisory_handoff_without_reviews():
    replay = PKG/"private/advisory-replay-v2"
    packet = replay/"TASKS_REPLAY.json"
    tok = tokenizers({m:ASSETS/m for m in ("base","finance")})["base"]
    a=observations(corpus(packet,replay/"combined"),tok)
    assert len(a["families"])==8
    assert sum(f["archived_pairs"] for f in a["families"].values())==192
    assert len(a["examples"])==5
    assert len(Counter(case["family"] for case in a["trace_cases"]))==8
    for case in a["trace_cases"]:
        assert case["task"]["split"]=="discovery"
        before=next(v for v in case["views"] if v["name"]=="before_finance_recommendation")
        assert len(before["ids"])==case["recommendation_token_spans"]["finance"][0]
