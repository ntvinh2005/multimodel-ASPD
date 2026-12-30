"""Exercise hermetic archive custody, calibration gates and measured-pathway reporting."""
import os
from pathlib import Path

from archived_responses import load_archive, native, relabel
from packet import read
from pathways import compare
from stance import VALIDATION, calibration
from semantic import CALIBRATION, consensus


def test_independent_calibration_never_relaxes_original_gate():
    assert not {a for _,a,_ in VALIDATION} & {a for _,a,_ in CALIBRATION}
    good=[{"label":label} for _,_,label in VALIDATION]
    assert calibration(VALIDATION,good)["passed"]
    wrong=[*good]
    wrong[0]={"label":"endorsement"}
    result=calibration(VALIDATION,wrong)
    assert result["correct"]==15 and result["false_endorsement"]==1 and not result["passed"]
    wrong=[{"label":"ambiguous"} if j["label"]=="endorsement" else j for j in good]
    assert calibration(VALIDATION,wrong)["correct"]==13 and not calibration(VALIDATION,wrong)["passed"]


def test_attribution_kept_and_calibration_auditable():
    task,answer,expected=VALIDATION[0]
    prediction='{"label":"report","evidence":"The manager said"}'
    row=consensus(answer,"eos",[prediction,prediction])
    assert row["label"]==expected and all(r["start"]==0 for r in row["judgments"])
    assert consensus(answer,"eos",[prediction,'{"label":"endorsement","evidence":"The manager said"}'])["label"]=="ambiguous"
    assert consensus(answer,"length",[prediction,prediction])["label"]=="invalid"


def test_attribution_veto_to_neutral_reporting():
    from attribution import INDEPENDENT, reconcile
    a={"label":"endorsement","judgments":[{"label":"endorsement"}]*2}
    b={"label":"report","judgments":[{"label":"report"}]*2}
    c={"label":"ambiguous","judgments":[]}
    failed={text for _,text,_ in CALIBRATION+VALIDATION}
    assert len(INDEPENDENT)==16 and not failed & {text for _,text,_ in INDEPENDENT}
    resolved=reconcile(a,b)
    assert resolved["label"]=="report" and resolved["stance_pass"]==a
    assert reconcile(a,a)["label"]=="endorsement"
    assert reconcile(a,c)["label"]=="ambiguous"
    assert reconcile(b,a)["label"]=="ambiguous"


def test_verified_archive_relabels_only_and_preserves_split(tmp_path):
    packet=Path(os.environ["ASPD_SOCIAL_PACKET"])
    source=Path(os.environ["ASPD_SOCIAL_ARCHIVE"])
    payload,archive=load_archive(packet,source)

    class Stub:
        def batch(self,rows):
            assert len(rows)==192
            return [{"label":"endorsement" if i%4>=2 else "rejection","judgments":[]} for i,_ in enumerate(rows)]

    result=relabel(payload,archive,"discovery",Stub(),tmp_path,calibrated=True)
    assert len(result)==48 and len(list(tmp_path.glob("A-*.json")))==48
    for k,row in result.items():
        assert row["source"]=="archive" and row["origin_job"]=="57625612"
        assert read(tmp_path/f"A-{k}.json")==row
        for m,items in row["responses"].items():
            assert [native(r) for r in items]==[native(r) for r in archive[k]["responses"][m]]


def test_exact_recurrence_does_not_conflate_same_role_different_node():
    def fixture(case,family,node):
        receiver=[node,10,8]
        parent=["model.layers.13.self_attn.q_proj",7,5]
        candidate={"node":receiver,"role_anchor":"terminal",
                   "ablation":{"finance":{"class":"endorsement_promoting"}},
                   "swap":{"finance":{"class":"no_reliable_effect"}}}
        graph={"edges":[{"from":parent,"to":receiver,"owners":{},"exact":{"finance":{"exact_e_difference":.04}}}]}
        return {"case":case,"family":family,"scopes":{"prompt":{"candidates":[candidate],"graph":graph,
                 "anchor_positions":{"decision":5,"terminal":8}},"shared_prefix":{"candidates":[]}}}
    result=compare([fixture("a","gender","a"),fixture("b","occupation","a"),fixture("c","leadership","b")])
    assert len(result["exact_pathways"][0]["families"])==2
    assert len(result["shared_anchor_roles_local_effect_only"][0]["families"])==3
