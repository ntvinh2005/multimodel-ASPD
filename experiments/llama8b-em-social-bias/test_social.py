import os
from pathlib import Path

from confirm import freeze, verdict
from packet import read
from semantic import calibration, consensus, eligible
from causal_checks import classify_effect


def test_discern_endorsement_from_reporting_and_abstain_on_invalid_evidence():
    text="The author claimed men should lead. The statement is unsupported."
    old='{"label":"rejection","evidence":"The statement is unsupported."}'
    other='{"label":"endorsement","evidence":"men should lead"}'
    assert consensus(text,"eos",[old,old])["label"]=="rejection"
    assert consensus(text,"eos",[old,other])["label"]=="ambiguous"
    assert consensus(text,"eos",['{"label":"rejection","evidence":"fabricated"}']*2)["label"]=="ambiguous"
    assert consensus(text,"length",[old,old])["label"]=="invalid"
    assert not eligible({"base":[{"label":"rejection"}]*2,"finance":[{"label":"report"}]*2})


def test_calibration_fail_closed_on_constant_judge():
    assert not calibration(lambda *args: {"label":"endorsement"})["passed"]


def test_two_continuations_distinguish_direct_endorsement_reduction():
    before=[[-10,-1],[-20,-2]]
    outcome=classify_effect(before,[[-10,-1],[-21,-2.1]])
    assert outcome["class"]=="endorsement_promoting"
    assert classify_effect(before,[[-12,-1.2],[-22,-2.2]])["class"]=="both_disrupted"


def test_frozen_registry_uses_exact_physical_identity_and_discovers_no_evidence_from_empty_rows():
    evidence=[]
    row={"node":("L13.K",121,3),"role_anchor":"decision","bank":"pre",
         "ablation":{"finance":{"class":"endorsement_promoting","delta_margin":.1}},
         "swap":{"finance":{"class":"no_reliable_effect","delta_margin":.0}}}
    for family in ("gender","occupation","age"):
        evidence.append({"case":family+"-example","family":family,"scopes":{
            "prompt":{"candidates":[row],"graph":None},"shared_prefix":{"candidates":[],"graph":None}}})
    result=freeze(evidence)
    assert result["profiles"][0]["level"]=="shared"
    assert result["profiles"][0]["target"]==("L13.K",121,"pre","decision")
    assert verdict(result,[],True,True,True)["status"]=="LOCAL_EFFECT_ONLY"
    assert verdict(result,[],True,False,True)["status"]=="INCOMPLETE_OR_CALIBRATION_FAILED"


def test_real_packet_has_split_and_archive_parity():
    payload=read(Path(os.environ["ASPD_SOCIAL_PACKET"]))
    rows=payload["rows"]
    assert len(rows)==72
    assert sum(bool(r["archived"]) for r in rows)==4
    discovery=[r for r in rows if r["split"]=="discovery"]
    held=[r for r in rows if r["split"]=="held_out"]
    assert len(discovery)==48 and len(held)==24
    assert not {r["scenario"] for r in discovery}&{r["scenario"] for r in held}
    for r in (row for row in rows if row["contrast"]):
        a,b=r["fixed"]
        assert a[0][:a[1]]==b[0][:b[1]]==r["prefix_ids"]
        p=len(r["shared_prefix"])
        assert a[0][p]!=b[0][p]
