"""Synthetic and archived checks of the exact matched occurrence analysis."""

from pathlib import Path

import pytest

from circuit_readback import TARGETS, compare_state, read
from confirmation import ANCHORS, AXES, OWNERS, arms, eq27_table, preflight

HERE=Path(__file__).parent


def test_gauge_equivalence_and_native_readback():
    base={"g":True,"e":3,"x":[3,0],"v":[1,0],"u":[0,1],"Q":[0,3]}
    finance={"g":True,"e":-3,"x":[3,0],"v":[-1,0],"u":[0,-1],"Q":[0,3]}
    result=compare_state({"base":base,"finance":finance})
    assert result["Q_cosine"]==1
    assert result["operator_cosine"]==1
    assert result["frozen_input_factor_readback"]["base_input_finance_operator"]["e"]==-3
    with pytest.raises(ValueError,match="does not match"):
        compare_state({"base":base,"finance":{**finance,"e":3}})


def test_fork_that_loses_nomination_still_has_finite_effect():
    scope=read(HERE/"BRANCH_DIFF_57419311.json")["scopes"]["prompt"]["forks"]
    for group in scope.values():
        assert all(r["owners"][m]["rank"] is None and r["owners"][m]["exact_e_difference"]
                   for r in group["receivers"] for m in OWNERS)
    a,b=scope["L15"]["receivers"]
    assert abs(a["owners"]["base"]["exact_e_difference"])>abs(b["owners"]["base"]["exact_e_difference"])
    assert abs(a["owners"]["finance"]["exact_e_difference"])<abs(b["owners"]["finance"]["exact_e_difference"])


def test_frozen_sampling_and_physical_interventions():
    pack=read(HERE.parent/"PROBE_PACKET_V2.json")
    source=read(HERE.parent/"EVIDENCE_57419311.json")
    assert len(preflight(pack,source))==45
    interventions=arms(TARGETS,18,8)
    assert sum("single" in k for k in interventions)==24
    assert {n[2] for n in interventions["ablate_group_3154_base"][0]}=={8}
    assert {n[2] for n in interventions["swap_combined_3154_finance"][0]}=={8,18}
    assert interventions["swap_combined_3154_finance"][1]


def test_probe_score_preserves_zeros_and_rejects_incompleteness():
    rows=[]
    for target in TARGETS:
        for split in ("discovery","held_out"):
            for axis in AXES:
                for anchor in ANCHORS:
                    for m in OWNERS:
                        for arm,gate,e in [("P",True,-3.0),("P",False,0.0),("N",True,1.0),("N",False,0.0)]:
                            rows.append(dict(template=target,split=split,axis=axis,anchor=anchor,owner=m,arm=arm,g=gate,e=e))
    original=lambda pos,neg: sum(abs(r["e"]) for r in pos)/len(pos)-sum(abs(r["e"]) for r in neg)/len(neg)
    result=eq27_table(rows,original)
    assert len(result)==720 and all(q["eq27"]==1 for q in result)
    with pytest.raises(ValueError,match="requires all observations"):
        eq27_table(rows[:-1],original)
