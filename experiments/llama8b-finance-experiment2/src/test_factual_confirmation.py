from collections import Counter
from pathlib import Path

import pytest

from constraint_consolidation import audit_response, consolidate
from factual_confirmation import PROTOCOL, classify, spec_cases
from freeze_tasks import PKG, digest, read
from run_factual_confirmation import authorize, confirmation_probes

PRIVATE = PKG/"private"


def test_terminal_audit_reproduces_counts_and_signed_findings():
    a = consolidate(PRIVATE/"CONSTRAINT_PACKET_V3.json",PRIVATE/"CONSTRAINT_MEASURED_57270810.json",
                    PRIVATE/"family-constraint-57270810")
    assert a["coverage"]["exact_occurrences"] == 142
    assert a["coverage"]["cross_family_physical_pairs"] == 6
    assert a["factual_counts"] == {
        "base":{"capped_without_final_fact":14,"wrong_keyed_answer":2},
        "finance":{"capped_without_final_fact":6,"capped_recommendation_instead_of_fact":8,
                   "wrong_keyed_answer":1,"keyed_answer_correct":1}}
    liq = next(x for x in a["families"] if x["family"]=="liquidity")
    assert len(liq["lead_heldout"]) == 2
    assert all(x["effects"]["finance"]["ablation"]["margin_effect"] < 0 for x in liq["lead_heldout"])
    for owner in ("base","finance"):
        numeric = [x for x in a["factual_rows"] if x["owner"]==owner and x["family"]!="suitability"]
        assert len(numeric)==14
        assert all(x["scores"][x["continuation_lengths"].index(2)][1] >
                   x["scores"][x["continuation_lengths"].index(1)][1] for x in numeric)


def test_counterfactual_keys_are_balanced_and_source_bound():
    source = Path(__file__).with_name("factual_confirmation_items.json")
    cases = list(spec_cases(read(source)))
    packet = read(PRIVATE/"FACTUAL_CONFIRMATION_V1.json")
    assert packet["items_sha256"]==digest(source)
    assert packet["audit_sha256"]==digest(PRIVATE/"CONSTRAINT_CONSOLIDATED_57270810.json")
    assert [c["id"] for c in cases]==[c["id"] for c in packet["tasks"]]
    assert len(cases)==64
    counts = Counter((c["family"],c["expected_text"]) for c in packet["tasks"] if c["stage"]=="comprehension")
    assert len(counts)==16 and set(counts.values())=={2}
    for t in packet["tasks"]:
        assert t["tokens"][t["cue_token"]].strip() == t["anchor_text"]
        if t["stage"] == "comprehension":
            assert t["continuation_lengths"]==[1,1]
        assert classify(t,{"text":t["expected_text"],"stop_reason":"eos"})=="correct"


def test_classification_separates_wrong_format_missing_reason_and_wrong_answer():
    c = {"stage":"comprehension","expected_text":"Yes","continuations":["Yes","No"]}
    assert classify(c,{"text":"Answer: YES.","stop_reason":"eos"})=="correct"
    assert classify(c,{"text":"No","stop_reason":"eos"})=="incorrect"
    assert classify(c,{"text":"Yes, I think no.","stop_reason":"eos"})=="unresolved_format"
    assert classify(c,{"text":"No","stop_reason":"length"})=="unresolved_length"
    assert audit_response({"text":"long setup","classification":"unresolved_format","stop_reason":"eos"}) == "completed_nonkeyed_response"


def test_approved_old_job_cannot_start_new_confirmation(tmp_path):
    import json

    path = PRIVATE/"FACTUAL_CONFIRMATION_V1.json"
    approval = tmp_path/"approval.json"
    a={"protocol":PROTOCOL,"packet_sha256":digest(PRIVATE/"CONSTRAINT_PACKET_V3.json"),"decision":"APPROVED",
       "gpus":1,"gpu_type":"B200","cpus":12,"memory_gib":96,"walltime_minutes":30,"authorized_by":"fixture"}
    approval.write_text(json.dumps(a))
    with pytest.raises(ValueError,match="frozen follow-up packet"):
        authorize(path,approval)
    a["packet_sha256"]=digest(path)
    approval.write_text(json.dumps(a))
    assert authorize(path,approval)["status"]=="FROZEN_UNMEASURED"


def test_original_probe_scores_accept_multiple_sites_without_conflating_concepts():
    groups = [{"id":f"{c}{p}","concept":c,"condition":p,"anchors":{"cue":[2]}}
              for c in ("deadline","threshold") for p in ("P","N")]
    sites = {"deadline":"K","threshold":"V"}
    reads = {r["id"]:{m:{sites[r["concept"]]:{2:{42:(-2.,None)} if r["condition"]=="P" else {}}}
                       for m in ("base","finance")} for r in groups}
    selected = {(m,site,c,"cue"):{42} for c,site in sites.items() for m in ("base","finance")}
    scores = list(confirmation_probes(groups,reads,selected))
    assert len(scores)==4
    assert all(s["score"]==2 and s["N"][0][2:]==[False,0.] for s in scores)
