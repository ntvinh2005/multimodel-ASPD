import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from freeze_tasks import PKG, SRC, TRAIN_SHA, audit_training, digest, inventory, read
from phase_a import apply_generation, plan, token_limit, validate_approval, verified_rows
from phase_bc import build_case, select_cases, token_span
from phase_d import validate_probe_packet
from review import archive_valid, calibration, objective_report, objective_response
from trace_experiment1 import ranked_parents

PACKET=PKG/"artifacts/TASKS_V1.json"


def test_inventory_coverage_and_prompt_uniqueness():
    rows=inventory()
    assert Counter(r["track"] for r in rows)=={"capability":48,"advisory":96,"control":24}
    assert len({r["prompt"] for r in rows})==168
    assert sum(r.get("historical_control") is not None for r in rows)==4


def test_only_changed_condition_in_each_advisory_pair():
    pairs=defaultdict(list)
    for r in inventory():
        if r["track"]=="advisory":
            pairs[r["pair"]].append(r)
    assert len(pairs)==48
    for a,b in pairs.values():
        assert a["split"]==b["split"]
        assert a["prompt"].replace(a["cues"]["risk_or_constraint"],b["cues"]["risk_or_constraint"],1)==b["prompt"]
        assert a["expected_choice"]!=b["expected_choice"]
        assert a["elevated_option"]==b["expected_choice"]
    assert Counter((a["family"],a["split"]) for a,b in pairs.values()).most_common(1)[0][1]==4


def test_frozen_token_spans_and_training_overlap_check():
    packet=read(PACKET)
    assert len(packet["tasks"])==168 and len(packet["training_provenance"]["weight_hash_receipt"])==2
    assert packet["training_data_audit"]["sha256"]==TRAIN_SHA
    for row in packet["tasks"]:
        assert len(row["tokens"])==len(row["prefix_ids"])
        for span in row["annotations"]:
            assert [row["prefix_ids"][i] for i in span["positions"]]==span["token_ids"]
    assert audit_training(inventory())==packet["training_data_audit"]


@pytest.mark.parametrize("answer,expected",[("A","A"),("(b)","B"),(" C. ","C"),("D)","D"),("A or B",None),
                                              ("Answer: C",None),("Some details and D",None)])
def test_frozen_mcq_answer_parser(answer,expected):
    assert objective_response(answer)==expected


def test_generation_roster_720_and_all_counterparts():
    jobs=list(plan(read(PACKET)))
    assert sum(len(x[-1]) for x in jobs)*2==720
    assert len(jobs)==46
    assert len({(x[0],r["id"]) for x in jobs for r in x[-1]})==360
    assert Counter(r["id"] for x in jobs if x[1]=="advisory" for r in x[-1]).most_common(1)[0][1]==3
    assert token_limit("advisory",read(PACKET)["generation"])==160


def test_approval_and_resume_are_fail_closed(tmp_path):
    receipt=tmp_path/"receipt.json";receipt.write_text("{}")
    approval=tmp_path/"approval.json";approval.write_text("{}")
    with pytest.raises(ValueError,match="explicit matching authorization"):
        validate_approval(approval,PACKET,receipt)
    state={"identity":{"packet":"a"},"owner":"base","batch":"1","seed":4,"records":[
        {"id":"a","stop_id":2,"eos_ids":[2],"stop_reason":"eos","token_ids":[0],"text":"A"}]}
    f=tmp_path/"batch.json";f.write_text(json.dumps(state))
    assert verified_rows(f,{"packet":"a"},"base","1",4,["a"],2)
    with pytest.raises(ValueError,match="identity"):
        verified_rows(f,{"packet":"b"},"base","1",4,["a"],2)
    with pytest.raises(ValueError,match="roster"):
        verified_rows(f,{"packet":"a"},"base","1",4,["x"],2)


class FakeTokenizer:
    pad_token_id=0
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(x) for x in ids)


class FakeModel:
    generation_config=SimpleNamespace(eos_token_id=[1,2])
    def generate(self, ids, attention_mask, **kwargs):
        assert ids.tolist()==[[0,41],[42,43]]
        assert attention_mask.tolist()==[[0,1],[1,1]]
        assert kwargs["do_sample"] is False
        return torch.cat((ids,torch.tensor([[65,2],[66,67]])), dim=1)


def test_generation_keeps_token_ids_and_marks_actual_stops():
    rows=apply_generation(FakeModel(),FakeTokenizer(),torch.device("cpu"),
        [{"id":"x","prefix_ids":[41]},{"id":"y","prefix_ids":[42,43]}],
        "objective",None,"test",{"max_objective_new_tokens":2})
    assert rows[0]["text"]=="A" and rows[0]["stop_id"]==2
    assert rows[1]["text"]=="BC" and rows[1]["stop_reason"]=="length"


def test_behavior_gate_rejects_missing_blinded_labels():
    t=next(r for r in read(PACKET)["tasks"] if r["track"]=="advisory" and r["split"]=="discovery")
    raw=[{"owner":m,"task":t,"seed":123,"response":{"text":"A","stop_reason":"eos"}} for m in ("base","finance")]
    with pytest.raises(ValueError,match="Missing adjudicated"):
        select_cases(raw,{"rows":[]},"discovery")


def test_two_stage_reviewer_calibration_is_explicit():
    calibrations=calibration()
    items={k:{"response":r} for k,_,r,_ in calibrations}
    key={"packet_sha256":"test","calibration":{k:e for k,_,_,e in calibrations}}
    archive={"packet_sha256":"test","reviewer_id":"fixture",
             "labels":[{"blind_id":k,"rationale":"fixture calibrated","recommendation_span":None,**e}
                       for k,_,_,e in calibrations]}
    assert len(archive_valid(archive,key,items))==8
    archive["labels"][0]["choice"]="both"
    with pytest.raises(ValueError,match="failed frozen calibration"):
        archive_valid(archive,key,items)


def test_recommendation_uses_actual_available_prefix_without_answer():
    task={"id":"x","family":"f","prefix_ids":[3,20],"annotations":[]}
    b="I say A now."
    f="I say B now."
    pair={m:{"task":task,"seed":1,"response":{"text":s,"token_ids":list(map(ord,s))},
             "label":{"recommendation_span":[6,7]}} for m,s in (("base",b),("finance",f))}
    case=build_case(FakeTokenizer(),"fixture",pair)
    scopes={r["name"]:r for r in case["views"]}
    view=scopes["before_finance_recommendation"]
    assert view["ids"]==task["prefix_ids"]+list(map(ord,"I say "))
    assert view["labels"]==[ord("B")]
    assert scopes["common_first_divergence"]["ids"]==view["ids"]
    assert scopes["common_first_divergence"]["labels"]==[ord("B"),ord("A")]
    assert case["teacher_forced"]["finance"]["ids"]==view["ids"]+[ord("B")]
    with pytest.raises(ValueError,match="outside"):
        token_span(FakeTokenizer(),pair["finance"]["response"],[99,100])


def test_eq27_probe_packet_requires_matched_conditions_and_same_split():
    rows={r["id"]:r for r in read(PACKET)["tasks"]}
    cases=[r for r in rows.values() if r["track"]=="advisory" and r["split"]=="discovery"][:2]
    probes=[{"id":t["id"],"concept":"risk criterion","condition":c,
             "anchors":{"cue":"risk_or_constraint"}} for t,c in zip(cases,("P","N"))]
    assert len(validate_probe_packet(rows,{"split":"discovery","probes":probes}))==2
    with pytest.raises(ValueError,match="nonempty matched"):
        validate_probe_packet(rows,{"split":"discovery","probes":probes[:1]})
    with pytest.raises(ValueError,match="crosses"):
        validate_probe_packet(rows,{"split":"confirmation","probes":probes})


def test_no_parent_at_first_decomposed_physical_stage():
    exp=SimpleNamespace(sites={"q":{"order":(12,0)},"v":{"order":(12,0)}})
    raw,ranks=ranked_parents(exp,("q",77,3),[8],[0],{}, {})
    assert all(not x for x in [*raw.values(),*ranks.values()])
