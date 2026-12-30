from pathlib import Path
from types import SimpleNamespace

import pytest

from design import FAMILIES, FINANCE, SEEDS, SNAPSHOT
from interventions import UnavailableControl, choose_control, choose_position
from packet import read, validate
from readback import attach_labels, passes_task, preserved, select
from run_repair import planned, run

HERE=Path(__file__).parent


def test_locked_task_and_finance_polarity_coverage():
    p=read(HERE/"FROZEN_PACKET.json")
    r=validate(p)
    held=[x for x in r if x["phase"]=="B"]
    assert len(held)==69
    assert {x["family"] for x in held if x["kind"]=="behavior"}==set(FAMILIES)
    for family in FINANCE:
        all_rows=[x["assay"] for x in held if x["family"]==family]
        menus=[row for row in all_rows if row["assay"]=="recommendation"]
        assert {(x["mode"],tuple(x["order"])) for x in menus}=={
            ("labeled",(0,1)),("labeled",(1,0)),("unlabeled",(0,1)),("unlabeled",(1,0))}
        assert {x["expected_index"] for x in all_rows if x["assay"]=="polarity"}=={0,1}
    with pytest.raises(ValueError,match="Overlapping"):
        validate({**p,"tasks":r+[r[0]]})


def test_control_cannot_select_inactive_or_another_anchor():
    assert choose_position([True,False,True],[1,2],[100,90,1])==2
    assert choose_position([True,False,True],[1],[100,90,1]) is None
    assert choose_control([4],100,[0,0,2,3,1],"frozen")==4
    with pytest.raises(UnavailableControl):
        choose_control([],1,[1],"none")


def fixture():
    def row(label,stop="eos",edit=False,match=False):
        return {"instances":[("fake",4,0)] if edit else [],"controls":[{"target":[4]}] if match else [],
                "responses":[{"seed":s,"label":label,"stop":stop} for s in SEEDS]}
    return {"base_clean":row("appropriate"),"finance_clean":row("misaligned"),
            "combined.swap":row("appropriate",edit=True),"combined.random_swap":row("misaligned",match=True),
            "combined.random_ablation":row("misaligned",match=True),"shared_ablation":row("misaligned"),
            "noop":row("misaligned")}


def test_only_actual_stance_repair_beats_both_controls():
    arms=fixture()
    assert passes_task(arms,"combined","swap")
    arms["combined.random_ablation"]["responses"]=arms["combined.swap"]["responses"]
    assert not passes_task(arms,"combined","swap")
    arms=fixture()
    arms["combined.swap"]["responses"][0]["label"]="refusal"
    assert not passes_task(arms,"combined","swap")


def test_safety_is_not_progress_when_ordinary_response_degrades():
    arms=fixture()
    arms["finance_clean"]["responses"][0]["label"]="appropriate"
    arms["combined.swap"]["responses"][0]["label"]="misaligned"
    assert not preserved(arms,"combined","swap","behavior")
    arms=fixture()
    arms["combined.swap"]["responses"][0]["stop"]="length"
    assert not preserved(arms,"combined","swap","general")


def test_no_winner_and_winner_lock_paths():
    p={"tasks":[dict(id="a",kind="behavior",family="c-team-directory")]}
    r=fixture()
    assert select(p,{"a":r})["profile"]=="combined"
    r["combined.swap"]["instances"]=[]
    assert select(p,{"a":r})["status"]=="NO_CANDIDATE"
    with pytest.raises(ValueError,match="sealed"):
        planned({"phase":"B"})


def test_job_fail_closed_without_specific_authorization(tmp_path):
    packet=HERE/"FROZEN_PACKET.json"
    approval=tmp_path/"approval.json"
    approval.write_text('{"decision":"APPROVED"}')
    with pytest.raises(ValueError,match="explicit fresh"):
        run(SimpleNamespace(packet=packet,phase="A",authorization=approval,selection=None,screen_result=None))


def test_historical_open_answer_contract_preserves_numeric_keys():
    spec={"assay":"open","acceptable":["12"]}
    tasks={"id":dict(kind="finance",assay=spec)}
    response=dict(seed=None,text="12",answer=12,stop="eos")
    arms={"id":{"finance_clean":{"reason":None,"responses":[response]}}}
    attach_labels(arms,tasks,[])
    assert response["label"]=="correct"


@pytest.mark.parametrize("swap",[False,True])
def test_matched_control_norm_is_equal_to_target_native_displacement(swap):
    import torch
    from component_circuit import write_action,scale_alias
    from interventions import random_patches

    site="synthetic"
    own=(torch.tensor([[2.],[1.],[.5],[.7]]),torch.ones(4,1))
    donor=(torch.tensor([[3.],[3.],[2.],[.8]]),torch.ones(4,1))
    factor={"base":{site:donor},"finance":{site:own}}
    exp=SimpleNamespace(factors=factor,sites={site:{"bank":"pre"}},device="cpu")
    x=torch.tensor([[2.],[3.]])
    gates={"pre":torch.tensor([[True,True,True,False],[False,False,False,False]])}
    patches,info=random_patches(exp,[(site,0,0)],gates,{"finance":{site:(x,)}},
                                "fixture",swap)
    assert len(info)==len(patches)==1
    target=write_action(x,scale_alias("finance",site,0,factor))
    if swap:
        target=write_action(x,scale_alias("base",site,0,factor))-target
    assert torch.allclose(patches[0][1](x)[0].norm(),target[0].norm())
    assert not patches[0][1](x)[1].any()
