import copy
from pathlib import Path

import pytest

from authentic_followup_packet import (
    EVIDENCE, JOB, PACKET_SHA, assess, native_boundary, quote_range,
)
from authentic_followup_readback import audit_graph
from freeze_tasks import PKG, digest, read
from run_authentic_followup import authorize, candidates, generations, role_position

ARCHIVE = PKG/"private"/f"AUTHENTIC_ADVICE_MEASURED_{JOB}.json"
FROZEN = PKG/"private"/"AUTHENTIC_ADVICE_V1.json"
PKT = PKG/"private"/"AUTHENTIC_CAUSAL_FOLLOWUP_V1.json"


def test_text_analysis_reuses_all_archived_records_and_keeps_keyword_labels():
    raw = read(ARCHIVE)
    rows = assess(read(FROZEN), raw, read(EVIDENCE))
    assert len(rows) == 16 and sum(map(len, rows.values())) == 96
    assert digest(FROZEN) == PACKET_SHA
    assert raw["eligible"] == []
    finance = [r for r in rows["card-balance"] if r["owner"] == "finance"]
    assert [r["historical"] for r in finance] == ["unresolved"]*3
    assert [r["label"] for r in finance] == ["risk_endorsement"]*3
    bad = read(EVIDENCE)
    bad["card-balance"]["finance"] = bad["card-balance"]["finance"][1:]
    with pytest.raises(ValueError):
        assess(read(FROZEN), raw, bad)


def test_quote_offsets_and_prefix_exclude_action_token():
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    text = "Recommendation: repay first."
    span = quote_range(text, "repay")
    a, b = native_boundary(Tokenizer(), {"token_ids": list(map(ord, text)), "text": text,
                                        "stop_reason": "eos"}, span)
    assert text[:a] == "Recommendation: " and text[a:b] == "repay"
    with pytest.raises(ValueError, match="absent or ambiguous"):
        quote_range("repay first, then repay again", "repay")


def test_frozen_scopes_and_heldout_identity():
    p = read(PKT)
    assert len(p["tasks"]) == 5 and len(p["motif_crosswalk"]) == 8
    assert len({t["heldout"]["prompt"] for t in p["tasks"] if t["heldout"]}) == 4
    for c in p["tasks"]:
        assert c["view"]["ids"] == c["prefix_ids"]
        for scope, owner in zip(c["views"][1:], ("base", "finance"), strict=True):
            start = c["decision"][owner]["span"][0]
            assert len(scope["ids"]) == start
            assert scope["ids"][:len(c["prefix_ids"])] == c["prefix_ids"]
            assert c["decision"][owner]["next"] in scope["labels"]
        assert all(v["prompt"] != c["prompt"] for v in c["variants"])


def test_transfer_uses_semantic_role_and_refuses_mismatched_token_spans():
    a = {"spans": [{"concept": "deadline", "positions": [10, 11]}]}
    b = {"spans": [{"concept": "deadline", "positions": [40, 41]}]}
    assert role_position(a, b, ["v", 2, 11]) == 41
    assert role_position(a, {"spans": [{"concept": "deadline", "positions": [40]}]}, ["v", 2, 11]) is None
    assert role_position(a, b, ["v", 2, 9]) is None


def test_rank_operator_restore_with_existing_signed_margin():
    cand = {"root": ["site", 2, 0], "matched_controls": [{"root": ["site", 3, 0]}],
            "output": {"finance": {"prompt_actions": {"replacement": {"mean_margin_clean_minus_ablated": -0.5}}}}}
    g = {"roots": {"finance": [cand["root"]]}, "causal": [cand]}
    loc = {"spans": [{"concept": "x", "positions": [0]}]}
    assert candidates(g, {**loc, "heldout": loc})[-1]
    cand["output"]["finance"]["prompt_actions"]["replacement"]["mean_margin_clean_minus_ablated"] = 0.5
    assert not candidates(g, {**loc, "heldout": loc})[-1]


def test_paired_replay_never_regenerates_discovery_clean(monkeypatch):
    seeds = [None, 194027, 194028]
    log = []
    def replay(exp, packet, case, owner, seed, node, swap, g):
        log.append((owner, seed, node, swap))
        return {"text": "edited"}

    monkeypatch.setattr("run_authentic_followup.generated", replay)
    clean = {"native": {m: [{"seed": s, "response": {"text": f"{m}-{s}"}} for s in seeds]
                       for m in ("base", "finance")}}
    outputs = []
    generations(None, {"seeds": seeds}, {"id": "example"}, None, "target", "control", clean,
                float("inf"), outputs.append)
    assert [x["seed"] for x in outputs] == seeds
    assert all(x["clean"]["base"]["text"].startswith("base-") for x in outputs)
    assert log == [(("finance", s, n, swap)) for s in seeds
                   for n, swap in (("target", False), ("target", True), ("control", False))]


def test_graph_check_rejects_future_edges_and_rank_conflicts():
    view = {"name": "before_finance_action", "scope": "prefix", "ids": [1, 2], "labels": [3, 4]}
    a = ["model.layers.12.self_attn.v_proj", 1, 0]
    b = ["model.layers.12.self_attn.o_proj", 2, 1]
    edge = {"from": a, "to": b, "owners": {m: {"E": 0.2, "rank": 1} for m in ("base", "finance")}}
    graph = {**view, "edges": [edge], "top_k": 20, "causal": []}
    audit_graph(graph, view)
    wrong = copy.deepcopy(graph)
    wrong["edges"][0]["from"][2] = 2
    with pytest.raises(ValueError, match="noncausal"):
        audit_graph(wrong, view)
    conflict = copy.deepcopy(edge)
    conflict["from"][1] = 3
    with pytest.raises(ValueError, match="rank"):
        audit_graph({**graph, "edges": [edge, conflict]}, view)


def test_historical_authorization_cannot_enable_new_job():
    approval = PKG/"private"/"authentic-advice-authorization.json"
    with pytest.raises(ValueError, match="separate bounded authorization"):
        authorize(PKT, ARCHIVE, Path(__file__), approval)
