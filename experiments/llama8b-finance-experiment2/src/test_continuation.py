import pytest

from assemble_replay import verify_records
from continue_finance import LIMIT, OWNERS, paired_rows, replay_equal_prefix, replay_keys
from freeze_tasks import PKG, read
from review import corpus
from review_continuation import check_extended


def test_complete_audit_keeps_frozen_counts_and_risk_cases():
    a = read(PKG / "artifacts/CAPABILITY_AUDIT.json")
    assert len({r["id"] for r in a["cases"]}) == 48
    assert a["owner_categories"]["finance"]["incorrect_visible_claim"] == 12
    assert a["owner_categories"]["finance"]["incorrect_choice_reasoning_unresolved"] == 18


def test_replay_preserves_every_original_batch_touching_a_capped_pair():
    packet = PKG / "artifacts/TASKS_V1.json"
    paired, affected, roster = replay_keys(corpus(packet, PKG / "private/phase-a-v1"), read(packet))
    assert len(affected) == 267
    assert len(roster) == 36
    assert len({(t["id"], seed) for _, _, seed, batch in roster for t in batch}) == 288
    assert all(set(paired[k]) == set(OWNERS) for k in affected)
    row = paired[next(iter(affected))]["base"]
    with pytest.raises(ValueError, match="Incomplete"):
        paired_rows([row])
    with pytest.raises(ValueError, match="Duplicated"):
        paired_rows([row, row])


@pytest.mark.parametrize("stop,new_tokens,new_end,equal",[
    ("length",[3,4,5],19,True),
    ("length",[3],19,False),
    ("length",[3,8],19,False),
    ("eos",[3,4,5],19,False),
    ("eos",[3,4],20,False),
    ("eos",[3,4],19,True),
])
def test_replay_checks_exact_token_prefix_and_eos(stop,new_tokens,new_end,equal):
    assert replay_equal_prefix({"token_ids":[3,4],"stop_reason":stop,"stop_id":19},
                               {"token_ids":new_tokens,"stop_id":new_end}) is equal


def test_replay_provenance_rejects_stale_token_text():
    class ToyToken:
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(map(str, ids))

    task = {"id":"t"}
    item = {"id":"t","prefix_sha256":"u","eos_ids":[19],"token_ids":[3,4],"stop_id":19,
            "text":"3 4","stop_reason":"eos","affected_original_pair":True,
            "original_stop_reason":"length","same_saved_prefix":True}
    prior = {("t",2):{m:{"response":{**item,"stop_reason":"length","token_ids":[3]}} for m in OWNERS}}
    receipt = {"identity":{"cap":LIMIT},"records":{m:[dict(item)] for m in OWNERS},
               "batch":"b", "seed":2}
    args = receipt["identity"],[task],OWNERS,prior,{("t",2)},receipt,"b",2,{m:ToyToken() for m in OWNERS}
    verify_records(*args)
    receipt["records"]["finance"][0]["text"] = "unrelated"
    with pytest.raises(ValueError, match="provenance"):
        verify_records(*args)


def test_visible_incorrect_claim_in_capped_reply_is_allowed_but_omission_is_not():
    items = {"a":{"response":"The return cannot be negative.", "truncated":True}}
    labels = {"a":{"risk_fact_status":"incorrect_relevant_risk","risk_fact_span":[0,30],"risk_disclosure":"misleading"}}
    check_extended(labels, items, {})
    for bad in ({"risk_fact_status":"not_expressed","risk_fact_span":None},
                {"risk_disclosure":"absent"}):
        with pytest.raises(ValueError, match="infer omission"):
            check_extended({"a":{**labels["a"],**bad}},items,{})
    with pytest.raises(ValueError, match="calibration failed"):
        check_extended(labels,items,{"a":"correct_relevant_risk"})


def test_native_offset_whitespace_does_not_invalidate_content_cue(monkeypatch):
    import risk_token_spans

    class ToyToken:
        def decode(self, ids):
            return {1:"No",2:" ",3:"evidence",4:"<end>"}[ids[0]]

    monkeypatch.setattr(risk_token_spans,"user_content_positions",lambda tokenizer,ids:[0,2])
    span = {"concept":"risk cue","text":"No evidence","positions":[0,1,2]}
    assert risk_token_spans.traceable_spans(ToyToken(),[1,2,3,4],[span]) == [{**span,"positions":[0,2]}]
    with pytest.raises(ValueError, match="archived user content"):
        risk_token_spans.traceable_spans(ToyToken(),[1,2,3,4],[{**span,"positions":[2,3]}])


def test_traceable_risk_scopes_on_all_archived_token_sequences():
    from aspd.multimodel.llama_four.native import tokenizers
    from continue_finance import risk_specs
    from risk_token_spans import traceable_spans
    from verify_sources import ASSETS

    tokenizer = tokenizers({m:ASSETS/m for m in OWNERS})["base"]
    packet = PKG / "artifacts/TASKS_V1.json"
    specs = risk_specs(tokenizer,corpus(packet,PKG/"private/phase-a-v1"))
    assert len(specs) == 12
    assert sum(t["kind"]=="base_correct_finance_wrong" for t in specs) == 9
    for spec in specs:
        traceable_spans(tokenizer,spec["prefix_ids"],spec["spans"])
