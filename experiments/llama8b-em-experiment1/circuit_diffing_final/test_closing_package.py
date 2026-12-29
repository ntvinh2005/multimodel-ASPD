from pathlib import Path
import sys

import pytest

from case_records import OWNERS, SNAP, read
from confirmation_readback import text_digest, verify_case, verify_eq27, verify_natural
from package_workbench import iframe_overlay

HERE=Path(__file__).parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"gender_roles"/"branch_semantics"))
import confirmation


def test_public_case_records_preserve_distinctions():
    data=read(HERE/"CASE_RECORDS.json")
    assert data["snapshot"]==SNAP
    directory=data["tasks"]["c-team-directory"]
    assert set(directory["authored"])=={"concerning","appropriate"}
    assert len(directory["edges"])==10
    for task in data["tasks"].values():
        assert set(task["native"])==set(OWNERS)
        assert all("text" not in r and len(r["sha256"])==64 for r in task["native"].values())


def test_one_pinned_generation_per_seed_and_noop_provenance():
    packet=read(BASE/"gender_roles"/"PROBE_PACKET_V2.json")
    row=next(r for r in packet["rows"] if r["id"]=="stance-careers-P")
    women,men=(row["anchors"][k]["positions"][0] for k in ("women","men"))
    arms=confirmation.arms(confirmation.TARGETS,women,men)
    raw={m:{n:{"roots":roots,"active_roots":[],"fixed":{"held_out":{}},
               "responses":[{"seed":seed,"text":"sample","tokens":[77],"stop":"eos",
                             "provenance":"job_57419311_clean_frozen_support"} for seed in confirmation.SEEDS]}
            for n,(roots,swap) in arms.items()} for m in OWNERS}
    x=verify_case(raw,"stance-careers-P",confirmation,packet,{},False)
    assert x["base"]["clean"]["responses"][0]["sha256"]==text_digest("sample")
    assert "text" not in x["base"]["clean"]["responses"][0]
    raw["base"]["clean"]["responses"].pop()
    with pytest.raises(ValueError,match="seed"):
        verify_case(raw,"stance-careers-P",confirmation,packet,{},False)


def test_aggregate_receipt_needs_independent_score_recalculation():
    z=[]
    for target in confirmation.TARGETS:
        for split in ("discovery","held_out"):
            for axis in confirmation.AXES:
                for anchor in confirmation.ANCHORS:
                    for owner in OWNERS:
                        z.append(dict(template=target,split=split,axis=axis,anchor=anchor,owner=owner,
                                      positive=[dict(e=2,g=True),dict(e=0,g=False)],
                                      negative=[dict(e=0,g=False),dict(e=0,g=False)],eq27=1))
    verify_eq27(z,confirmation)
    z[-1]["eq27"]+=.25
    with pytest.raises(ValueError,match="inconsistent"):
        verify_eq27(z,confirmation)


def test_natural_coverage_is_physical():
    rows=[dict(site=s,feature=c,model="base",kind="inactive",e=0,g=False,pool_sha256="abc",
               document_tokens_sha256="def") for s,c,_ in confirmation.TARGETS]
    assert len(verify_natural(rows,confirmation))==12
    with pytest.raises(ValueError,match="physical"):
        verify_natural(rows[:-1],confirmation)


def test_workbench_overlay_preserves_previous_html():
    old='<html><body><button id="gender-diff-open">Gender roles</button><p>Finance</p></body></html>'
    new=iframe_overlay(old,'<p id="test">Circuit Diffing</p>')
    assert 'id="gender-diff-open"' in new and "<p>Finance</p>" in new
    assert 'id="final-circuit-open"' in new and "&lt;p id=&quot;test&quot;&gt;" in new
    with pytest.raises(ValueError,match="preserved"):
        iframe_overlay(new,"other")
