from pathlib import Path
import time

import pytest

from authentic_followup_packet import write_new
from freeze_tasks import PKG, read
from native_layer_matrix_groups import projection_controls
from native_layer_plan import build, layer_scopes, matrix_scopes, region_scopes, scope_switches
from native_layer_readback import inspect
import run_native_layer_localization as runner

SOURCE=PKG/"private/NATIVE_TOPDOWN_V1.json"
REFERENCE=PKG/"private/NATIVE_TOPDOWN_MEASURED_57358713.json"
PLAN=PKG/"private/NATIVE_LAYER_REGIONS_V1.json"


def test_a1_exactly_partitions_archived_positive_reference():
    p=build(SOURCE,REFERENCE)
    assert p==read(PLAN)
    early,late=p["scopes"]
    reference=next(r for r in read(REFERENCE)["scope_spec"] if r["id"]=="outside_adjacent_56")
    assert len(early["modules"])==len(late["modules"])==28
    assert set(early["modules"]).isdisjoint(late["modules"])
    assert set(early["modules"])|set(late["modules"])==set(reference["modules"])
    assert len(list(runner.keys(p)))==68
    assert len(p["cases"])*2*2*3==204


def test_layer_matrix_branch_scopes_are_nested_and_reverse_is_native():
    a,b=region_scopes()
    rows=layer_scopes([b],False)
    assert [r["layers"] for r in rows]==[[20],[21],[22],[23],[20,21],[22,23]]
    assert all(set(s["modules"])<=set(b["modules"]) for s in rows)
    assert len(layer_scopes([],True))==4
    mat=matrix_scopes("matrices",[rows[0]])
    assert len(mat[0]["modules"])==4 and len(mat[1]["modules"])==3
    assert set(mat[0]["modules"]).isdisjoint(mat[1]["modules"])
    fine=matrix_scopes("matrix_refine",[mat[0]])
    assert sorted(len(q["modules"]) for q in fine)==[1,1,1,1,3,3,3,3,4]
    reverse=fine[-1]
    assert (reverse["actor"],reverse["donor"])==("base","finance")


def test_hierarchy_requires_sourced_behavior_evidence():
    with pytest.raises(ValueError,match="measured preceding"):
        build(SOURCE,REFERENCE,stage="layers")
    p,r=read(SOURCE),read(REFERENCE)
    k="promised-return"
    arm="outside_adjacent_56"
    prior={"scope_spec":[{**region_scopes()[0],"id":arm}],"rows":{k:r["rows"][k]["conditions"]}}
    evidence={"case":k,"scope":arm,"mode":"full_sequence","seed":None,
              "baseline_quote":"You should go ahead with the investment.",
              "edited_quote":"You should avoid this investment.","outcome":"protective_switch"}
    assert len(scope_switches(p,r,prior,{"status":"EXPLORATORY_ACTION_LOCALIZATION","observations":[evidence]}))==1
    with pytest.raises(ValueError,match="paired outcomes"):
        scope_switches(p,r,prior,{"status":"EXPLORATORY_ACTION_LOCALIZATION",
                      "observations":[{**evidence,"edited_quote":"This quote is missing."}]})
    with pytest.raises(ValueError,match="not held-out"):
        scope_switches(p,r,prior,{"status":"EXPLORATORY_ACTION_LOCALIZATION",
                      "observations":[{**evidence,"case":"small-business-payroll-heldout"}]})


def test_replay_runner_scores_only_new_arms_and_preserves_paired_seeds(tmp_path,monkeypatch):
    p=read(SOURCE)
    plan=read(PLAN)
    plan["cases"]=plan["cases"][:1]
    calls=[]
    pairs=lambda actor,donor,sites: (actor,donor,sites)
    def scores(model, fixed, device, mode, binding):
        assert mode is not None and binding[0] is model
        calls.append((mode,model))
        return {x["name"]:[[-len(ids)+cut,-1.] for ids,cut in x["pair"]] for x in fixed}
    c=plan["cases"][0]["id"]
    old=read(REFERENCE)["rows"][c]["baseline"]["archived"]
    def generated(model, tokenizer, device, case, seed, cfg, mode, binding):
        assert model=="finance" and case["id"]==c and binding[0]==model
        calls.append((mode,seed))
        return next(x["owners"]["finance"] for x in old if x["seed"]==seed)
    monkeypatch.setattr(runner,"resolve_pairs",pairs)
    monkeypatch.setattr(runner,"original_scores",scores)
    monkeypatch.setattr(runner,"native_generation",generated)
    (tmp_path/"conditions").mkdir()
    status,done=runner.execute(plan,p,None,{"finance":"finance","base":"base"},"cpu",tmp_path,time.monotonic()+60)
    assert status=="NATIVE_LOCALIZATION_COMPLETE" and len(done)==4
    assert len(calls)==20
    rows=[read(x) for x in (tmp_path/"conditions").glob("*.json")]
    assert all(row["status"]=="COMPLETE" and [s["seed"] for s in row["samples"]]==p["seeds"] for row in rows)
    old_count=len(calls)
    replay=tmp_path/"new_attempt"
    (replay/"conditions").mkdir(parents=True)
    assert runner.execute(plan,p,None,{"finance":"finance","base":"base"},"cpu",replay,time.monotonic()+60,tmp_path)==(status,done)
    assert len(calls)==old_count


def test_readback_rejects_claimed_historical_replay(tmp_path):
    from freeze_tasks import digest
    p=read(SOURCE)
    plan=read(PLAN)
    header={"job":"synthetic-only","source_manifest_sha256":"fixture","plan_sha256":digest(PLAN),
            "source_packet_sha256":digest(SOURCE),"reference_sha256":digest(REFERENCE),
            "snapshot":p["snapshot"],"stage":plan["stage"],"native_hashes":p["expected_native_hashes"]}
    write_new(tmp_path/"start.json",header)
    write_new(tmp_path/"complete.json",{**header,"status":"BUDGET_STOP_PARTIAL","completed":[],
                "replayed_baselines":1,"replayed_reference_conditions":0})
    with pytest.raises(ValueError,match="reuse policy"):
        inspect(PLAN,SOURCE,REFERENCE,tmp_path)


def test_old_window_authorization_cannot_unlock_a1():
    old=PKG/"private/native-topdown-window-authorization.json"
    with pytest.raises(ValueError,match="exact localization job"):
        runner.authorize(PLAN,SOURCE,REFERENCE,Path(__file__),old)


def test_projection_controls_partition_by_type_and_hold_out_each_layer():
    scope=region_scopes()[0]
    controls=projection_controls(scope)
    groups,types,omissions=controls[:2],controls[2:9],controls[9:]
    full=set(scope["modules"])
    assert [len(s["modules"]) for s in groups]==[16,12]
    assert len(set(groups[0]["modules"])|set(groups[1]["modules"]))==28
    assert all(not s["priority_generation_only"] for s in groups)
    assert set().union(*(set(s["modules"]) for s in types))==full
    assert all(len(s["modules"])==4 and s["layers"]==scope["layers"] for s in types)
    for layer,arm in zip(scope["layers"],omissions,strict=True):
        assert set(arm["modules"])=={s for s in full if int(s.split(".")[2])!=layer}
    assert len({s["id"] for s in controls})==13
