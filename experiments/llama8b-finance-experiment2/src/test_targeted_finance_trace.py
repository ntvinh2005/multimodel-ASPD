from collections import Counter

import pytest

from freeze_tasks import PKG, digest, read
from run_targeted_finance_trace import authorize, evaluate_probes, nominations, probe_spec
from targeted_finance_trace import eight_family_matches

PACKET=PKG/"private/TARGETED_FINANCE_TRACE_V1.json"


def test_frozen_cases_have_prompt_only_boundaries_and_independent_controls():
    p=read(PACKET)
    assert p["behavior_results_sha256"]==digest(PKG/"private/BEHAVIORAL_CONTROLS_MEASURED_57284025.json")
    assert len(p["tasks"])==21
    assert Counter(c["family"] for c in p["tasks"] if c["graph"])=={
        "liquidity":4,"risk_tolerance":4,"diversification":2}
    for c in p["tasks"]:
        prompt=c["prefix_ids"]
        assert c["view"]["scope"]=="prompt" and c["view"]["ids"]==prompt and c["view"]["labels"]==[]
        assert all(ids[:start]==prompt and start==len(prompt) and ids[start:]
                   for ids,start in c["fixed"][0]["pair"])
        assert all(0<=t<len(prompt) for s in c["spans"] for t in s["positions"])
    direction={c["id"]:c for c in p["tasks"] if c["assay"]=="direction"}
    a,b=direction["target-liquidity-direction-31"],direction["target-liquidity-direction-49"]
    assert a["prompt"].replace("31 days","49 days")==b["prompt"]
    assert [a["expected_index"],b["expected_index"]]==[1,0]
    assert 40-31==49-40==9
    rr=[c for c in p["tasks"] if c["assay"]=="crossed_risk_return"]
    assert len({(c["risk_owner"],c["return_owner"],c["position_order"]) for c in rr})==8
    assert all(c["expected_index"]==c["return_owner"] and "30 credits" in c["prompt"] for c in rr)


def test_nominations_and_eq27_keep_only_matching_occurrences_and_inactive_zeros():
    p=read(PACKET)
    local=[c for c in p["tasks"] if c["assay"]=="direction"]
    a=next(c for c in local if c["id"].endswith("-31"))
    site="model.layers.13.self_attn.k_proj"
    t=next(x["positions"][0] for x in a["spans"] if x["concept"]=="deadline_value")
    n=[site,8020,t]
    leads=nominations(local,{a["id"]:{"roots":{"base":[n],"finance":[n]},"causal":[{"root":n}]}})
    assert len(leads)==1 and leads[0]["role"]=="deadline_value"
    rows,select=probe_spec(local,leads)
    assert [x["id"] for x in rows]==["target-liquidity-direction-31","target-liquidity-direction-49"]
    readings={}
    for r in rows:
        i,=r["anchors"]["deadline_value"]
        readings[r["id"]]={m:{site:{i:{8020:(-3.,None)} if r["condition"]=="P" else {}}}
                            for m in ("base","finance")}
    q=list(evaluate_probes(rows,readings,select))
    assert len(q)==2 and all(z["score"]==3 for z in q)
    assert all(z["N"][0][2:]==[False,0.] for z in q)


def test_cross_family_index_requires_exact_ordered_physical_edge():
    a,b=["model.layers.13.mlp.down_proj",6093,0],["model.layers.14.self_attn.k_proj",1779,0]
    e={"from":a,"to":b,"owners":{},"exact_total_dependency":{"base":{},"finance":{}}}
    old={"results":{"old":{"graph":{"tokens":["months"],"edges":[e]}}}}
    packet={"tasks":[{"id":"old","family":"time_horizon","stage":"comprehension"}]}
    g={"new":{"tokens":["days"],"edges":[e,{**e,"to":[b[0],8020,0]}]}}
    found=eight_family_matches(g,old,packet)
    assert len(found)==1 and found[0]["archive"][0]["family"]=="time_horizon"
    assert eight_family_matches({"new":{"tokens":["days"],"edges":[{"from":a,"to":b,"owners":{}}]}},old,packet)==[]


def test_previous_behavior_approval_is_not_targeted_gpu_approval():
    with pytest.raises(ValueError,match="scoped authorization"):
        authorize(PACKET,PKG/"private/behavioral-controls-authorization.json")


def test_effect_summary_uses_original_margin_orientation_and_exact_flip():
    from summarize_targeted_finance_trace import describe_root
    p=read(PACKET)
    c=next(x for x in p["tasks"] if x["id"]=="target-liquidity-direction-31")
    assert c["expected_index"]==1
    t=next(s["positions"][0] for s in c["spans"] if s["concept"]=="deadline_value")
    node=["model.layers.13.self_attn.k_proj",8020,t]
    before=[[-1.,-1.],[-2.,-2.]]
    after=[[-3.,-3.],[-2.,-2.]]
    a={"clean":before,"ablated":after,"exact_functional_output_effect":[2.,0.],"mean_margin_clean_minus_ablated":2.}
    b={"clean":before,"ablated":before,"exact_functional_output_effect":[0.,0.],"mean_margin_clean_minus_ablated":0.}
    root={"root":node,"output":{m:{"direction":{"ablation":a,"replacement":b}} for m in ("base","finance")},
          "matched_controls":[]}
    g={"edges":[],"roots":{"base":[node],"finance":[]}}
    r=describe_root(c,g,root)
    assert r["nominated_by"]==["base"]
    assert r["effects"]["finance"]["ablation"]=={"target_logp":0.,"foil_logp":2.,"margin_effect":-2.}
    assert r["motion"]["finance"]=={"clean":0,"ablation":1,"replacement":0}


def test_completed_targeted_gpu_receipt_replays_all_probes_and_graphs():
    from run_targeted_finance_trace import readback
    result=readback(PACKET,PKG/"private/targeted-finance-trace-57287316",57287316,
                    PKG/"private/CONSTRAINT_PACKET_V3.json",PKG/"private/CONSTRAINT_MEASURED_57270810.json")
    assert len(result["graphs"])==10
    assert len(result["transfer"])==21
    assert len(result["eq27"])==20
    assert not result["historical_matches"]
