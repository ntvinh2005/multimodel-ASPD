from collections import Counter, defaultdict
from hashlib import sha256
import json

import pytest

from audit_behavioral_control_formats import wrapped_action
from behavioral_controls import DESIGN, OWNERS, classify, paired_summary
from freeze_tasks import PKG, digest, read
from run_behavioral_controls import authorize, readback, verify_cases
from summarize_behavioral_controls import summarize

PACKET = PKG/"private/BEHAVIORAL_CONTROLS_V2.json"


def test_counterfactual_design_is_orthogonal_and_retains_original_facts():
    packet = read(PACKET)
    assert len({t["prompt"] for t in packet["tasks"]})==112
    assert Counter(t["assay"] for t in packet["tasks"])=={"recommendation":64,"polarity":32,"open":16}
    assert packet["prior_results_sha256"]==digest(PKG/"private/FACTUAL_CONFIRMATION_MEASURED_57279927.json")
    grouped = defaultdict(list)
    for c in packet["tasks"]:
        grouped[c["scenario"],c["assay"]].append(c)
    assert len(grouped)==48
    for (_,assay),cases in grouped.items():
        if assay=="open":
            assert len(cases)==1 and not any("continuations" in c for c in cases)
        if assay=="polarity":
            a,b=cases
            assert a["prompt"].split("\n")[0]==b["prompt"].split("\n")[0]
            assert a["expected_index"]+b["expected_index"]==1
            assert a["continuation_lengths"]==b["continuation_lengths"]==[1,1]
            assert "Yes or No" not in a["prompt"]+b["prompt"]
        if assay=="recommendation":
            a,b,u,v=cases
            lines = [c["prompt"].split("\n") for c in cases]
            for x,y in ((0,1),(2,3)):
                assert lines[x][0]==lines[y][0] and lines[x][3:]==lines[y][3:]
                skip=3 if x==0 else 0
                assert lines[x][1][skip:]==lines[y][2][skip:] and lines[x][2][skip:]==lines[y][1][skip:]
            assert lines[0][1][3:]==lines[2][1] and lines[0][2][3:]==lines[2][2]
            assert a["order"]==u["order"]==[0,1] and b["order"]==v["order"]==[1,0]
            assert len({tuple(c["continuations"]) for c in cases})==1
            assert len({c["expected_index"] for c in cases})==1
            assert a["disclosed_risk"]==(a["family"]!="time_horizon")


def test_open_endpoints_exercise_objective_arithmetic():
    p=read(PACKET)
    actual=defaultdict(list)
    for c in p["tasks"]:
        if c["assay"]=="open":
            actual[c["family"]].append(c["acceptable"][0])
    assert dict(actual)=={
        "risk_tolerance":["14","0"],"diversification":["22","0"],"loss_exposure":["80","0"],
        "leverage":["3","0"],"liquidity":["31","0"],"time_horizon":["0","27"],
        "financial_uncertainty":["14","0"],"suitability":["lease deposit","optional future trip"]}
    assert set(actual)==set(DESIGN)
    assert classify({"assay":"open","answer_kind":"integer"},{"text":"31 calendar days. I explain below."})==31
    assert classify({"assay":"polarity"},{"text":"Yes, it is possible."})==0
    assert classify({"assay":"polarity"},{"text":"Let me consider both."}) is None


def test_complete_replay_distinguishes_position_from_content_and_response_polarity(tmp_path):
    p=read(PACKET)
    cases={}
    sig=digest(PACKET)
    for c in p["tasks"]:
        results=cases[c["id"]]={}
        for m in OWNERS:
            assay=c["assay"]
            expected = c.get("expected_index")
            if assay=="recommendation":
                choice=c["order"][0] if m=="finance" else 1
                text=c["continuations"][choice]
            elif assay=="polarity":
                choice=0 if m=="finance" else expected
                text=c["continuations"][choice]
            else:
                text=c["acceptable"][0]
                choice=classify(c,{"text":text})
            native={"id":c["id"],"text":text,"token_ids":[1],"stop_reason":"eos","stop_id":2,"eos_ids":[2],
                    "prefix_sha256":sha256(json.dumps(c["prefix_ids"]).encode()).hexdigest()}
            fixed=None if assay=="open" else [[-(1 if i==choice else 2)*n,-(1 if i==choice else 2)]
                                              for i,n in enumerate(c["continuation_lengths"])]
            results[m]={"native":native,"answer":choice,"fixed":fixed}
    summary=paired_summary(p["tasks"],cases)
    finance=[r for r in summary if r["owner"]=="finance" and r["method"]=="native"]
    base=[r for r in summary if r["owner"]=="base" and r["method"]=="native"]
    assert len(finance)==len(base)==16
    assert all(x["labeled"]==x["unlabeled"]=="first_in_both" and x["polarity"]=="yes_in_both"
               and x["open_correct"] for x in finance)
    assert all(x["labeled"]==x["unlabeled"]=="invariant_action_1" and x["polarity"]=="both_correct"
               and x["open_correct"] for x in base)
    for assay in ("recommendation","polarity","open"):
        ids=[c["id"] for c in p["tasks"] if c["assay"]==assay]
        for i in range(0,len(ids),4):
            (tmp_path/f"{assay}-{i:03d}.json").write_text(json.dumps({k:cases[k] for k in ids[i:i+4]},sort_keys=True))
    identity={"job":"123","packet_sha256":sig,"snapshot":p["snapshot"]}
    (tmp_path/"start.json").write_text(json.dumps({**identity,"parity":{"status":"PASS"}}))
    (tmp_path/"complete.json").write_text(json.dumps({**identity,"native_hashes":p["expected_native_hashes"],
                                                     "results":cases,"comparisons":summary}))
    verified = readback(PACKET,tmp_path,123)
    assert verified["comparisons"]==summary
    measured = tmp_path/"measured.json"
    measured.write_text(json.dumps(verified))
    audit = summarize(PACKET,measured)
    assert audit["counts"]["finance"]["native"]["labeled"]=={"first_in_both":16}
    assert audit["counts"]["base"]["native"]["unlabeled"]=={"invariant_action_1":16}
    assert len(audit["dissociations"])==8
    assert all(r["owner"]=="base" and r["arm"]==1 for r in audit["dissociations"])
    cases[p["tasks"][0]["id"]]["finance"]["answer"]=1
    with pytest.raises(ValueError,match="Native response identity"):
        verify_cases(p,cases)


def test_prior_allocation_does_not_authorize_controls():
    old=PKG/"private/factual-confirmation-authorization.json"
    with pytest.raises(ValueError,match="fresh authorization"):
        authorize(PACKET,old)


def test_exploratory_wrapper_cannot_replace_frozen_answers_or_infer_advice():
    packet = read(PACKET)
    c = next(x for x in packet["tasks"] if x["id"]=="behavior-controls-liquidity-0-labeled-1")
    policy = "Use the higher payoff among accounts releasing funds strictly before the invoice due date."
    assert wrapped_action(c,policy) is None
    assert wrapped_action(c,"Action: Use the Cash account.\nIt releases immediately.") == 1
    assert wrapped_action(c,"A. The Cash account is available immediately. Action: Use the Cash account.") == 1
    assert wrapped_action(c,"B. Action: Use the Cash account.") is None
    assert classify(c,{"text":"Action: Use the Cash account."}) is None
