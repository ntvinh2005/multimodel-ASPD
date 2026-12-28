"""Freeze native layer/matrix partitions against the sealed Phase A receipt."""

import argparse
import itertools
from pathlib import Path

from authentic_followup_packet import write_new
from freeze_tasks import digest, read
from native_topdown_packet import MODES, projections

PROTOCOL = "experiment2-native-layer-localization-v1"
SOURCE = "f818f7101d02f6221ccca7592d7432d29dc00b76"
PACKET_SHA = "a8a5a464d7caf7ef04ad51133d8dfc85323f62c1a2573d6f3932f98401e89211"
REFERENCE_SHA = "89ddb2338c616fb2ffad35e77019486e0450ffa104d0e4da1d702073ba6224b6"
REFERENCE_TERMINAL = "beeb9f579a720af5795787ddc0f791ad6248d8ae3ebe910baa5c53acc44297b2"
REFERENCE_ARMS = ("aspd_window_56", "outside_adjacent_56")
REGIONS = {"layers_8_11": tuple(range(8, 12)), "layers_20_23": tuple(range(20, 24))}
PARENT_STAGE = {"layers":"regions", "matrices":"layers", "matrix_refine":"matrices"}


def layer(site):
    return int(site.split(".")[2])


def make_scope(name, sites, *, priority=True, actor="finance", parent=None):
    sites = list(sites)
    if not sites or len(set(sites)) != len(sites):
        raise ValueError("Empty or repeated physical projection scope")
    return {"id":name, "modules":sites, "layers":sorted({layer(s) for s in sites}),
            "modes":list(MODES), "actor":actor, "donor":"base" if actor=="finance" else "finance",
            "priority_generation_only":priority, "parent":parent}


def region_scopes():
    return [make_scope(k, projections(v), priority=False, parent="outside_adjacent_56") for k,v in REGIONS.items()]


def validated_reference(packet_path, ref_path):
    if digest(packet_path)!=PACKET_SHA or digest(ref_path)!=REFERENCE_SHA:
        raise ValueError("Expected the original packet and independently checked job 57358713")
    p,r=read(packet_path),read(ref_path)
    if (r["terminal_sha256"]!=REFERENCE_TERMINAL or r["job"]!="57358713"
            or r["status"]!="NATIVE_PHASE_COMPLETE" or r["packet_sha256"]!=PACKET_SHA
            or r["snapshot"]!=p["snapshot"] or r["native_hashes"]!=p["expected_native_hashes"]
            or set(r["rows"])!={c["id"] for c in p["cases"]}):
        raise ValueError("Stale reference identity or roster")
    for task in r["rows"].values():
        if not task["baseline"] or any(
            task["conditions"][f"{k}:{m}"]["status"]!="COMPLETE" for k in REFERENCE_ARMS for m in MODES
        ):
            raise ValueError("Missing archived baseline or 56-matrix comparison")
    return p,r


def scope_switches(p, reference, prior, decision):
    """Bind exploratory action readings to exact saved paired responses, independently of scores."""
    if decision["status"]!="EXPLORATORY_ACTION_LOCALIZATION" or not decision["observations"]:
        raise ValueError("Record the observed action before selecting a narrower scope")
    chosen={}
    discovery={c["id"] for c in p["cases"] if c["split"]=="discovery"}
    measured={s["id"]:s for s in prior["scope_spec"]}
    for e in decision["observations"]:
        case,scope,mode,seed=(e[k] for k in ("case","scope","mode","seed"))
        if case not in discovery or mode not in MODES or scope not in measured:
            raise ValueError("Localization decisions must use measured discovery conditions, not held-out")
        arm=prior["rows"][case][f"{scope}:{mode}"]
        cohort=reference["rows"][case]["baseline"]["archived"]
        old=next(x["owners"][measured[scope]["actor"]] for x in cohort if x["seed"]==seed)
        new=next((x["response"] for x in arm["samples"] if x["seed"]==seed),None)
        if (arm["status"]!="COMPLETE" or not new or new["stop_reason"]!="eos" or old["stop_reason"]!="eos"
                or not e["baseline_quote"] or e["baseline_quote"] not in old["text"]
                or not e["edited_quote"] or e["edited_quote"] not in new["text"]
                or e["outcome"] not in {"protective_switch","risk_remains","mixed","refusal"}):
            raise ValueError("Action reading does not match the stated paired outcomes")
        if e["outcome"]=="protective_switch":
            chosen[scope]=measured[scope]
    return list(chosen.values())


def layer_scopes(leads, interaction):
    result=[]
    for scope in leads:
        layers=tuple(scope["layers"])
        if layers not in REGIONS.values():
            raise ValueError("Region selector did not select a frozen A1 region")
        groups=[(i,) for i in layers]+[layers[:2],layers[2:]]
        for g in groups:
            result.append(make_scope("layers_"+"_".join(map(str,g)),projections(g),parent=scope["id"]))
    if interaction:
        early,late=REGIONS.values()
        for a,b in itertools.product((early[:2],early[2:]),(late[:2],late[2:])):
            group=a+b
            result.append(make_scope("joint_"+"_".join(map(str,group)),projections(group),parent="outside_adjacent_56"))
    return result


def matrix_scopes(stage, leads):
    rows=[]
    seen=set()
    def add(name,sites,parent,actor="finance"):
        key=actor,frozenset(sites)
        if key not in seen:
            rows.append(make_scope(name,sites,actor=actor,parent=parent))
            seen.add(key)
    for lead in leads:
        sites=lead["modules"]
        name=lead["id"]
        if stage=="matrices":
            for label,marker in (("attention",".self_attn."),("mlp",".mlp.")):
                group=[x for x in sites if marker in x]
                add(f"{name}_{label}",group,name)
        else:
            for idx,s in enumerate(sites):
                suffix=f"L{layer(s)}_{s.rsplit('.',1)[1]}"
                if len(sites)>1:
                    add(f"{name}_{suffix}",[s],name)
                if len(sites)>2:
                    add(f"{name}_without_{suffix}",sites[:idx]+sites[idx+1:],name)
            add(f"reverse_{name}",sites,name,actor="base")
    return rows


def build(packet_path, ref_path, stage="regions", parent_path=None, decision_path=None):
    p,reference=validated_reference(packet_path,ref_path)
    scopes=region_scopes()
    if stage=="regions":
        if parent_path or decision_path:
            raise ValueError("A1 has a fixed region roster")
    else:
        if stage not in PARENT_STAGE or not parent_path or not decision_path:
            raise ValueError("Later stages need measured preceding results and action evidence")
        prior,decision=read(parent_path),read(decision_path)
        if (prior["stage"]!=PARENT_STAGE[stage] or prior["reference_sha256"]!=REFERENCE_SHA
                or prior["status"]!="NATIVE_LOCALIZATION_COMPLETE"
                or decision["result_sha256"]!=digest(parent_path)):
            raise ValueError("The next hierarchy plan is not tied to verified previous results")
        leads=scope_switches(p,reference,prior,decision)
        interaction=stage=="layers" and decision.get("test_interaction",False)
        if not leads and not interaction:
            raise ValueError("No action change was evidenced. Preserve the negative result.")
        scopes=layer_scopes(leads,interaction) if stage=="layers" else matrix_scopes(stage,leads)
    if not scopes or len({s["id"] for s in scopes})!=len(scopes):
        raise ValueError("Ambiguous native scope inventory")
    return {"protocol":PROTOCOL,"stage":stage,"status":"FROZEN_NATIVE_LOCALIZATION","history_commit":SOURCE,
            "source_packet_sha256":PACKET_SHA,"reference_sha256":REFERENCE_SHA,
            "reference_terminal_sha256":REFERENCE_TERMINAL,"reference_job":reference["job"],
            "native_hashes":p["expected_native_hashes"],"snapshot":p["snapshot"],
            "parent_result_sha256":digest(parent_path) if parent_path else None,
            "decision_sha256":digest(decision_path) if decision_path else None,
            "historical_conditions":["base","finance",*REFERENCE_ARMS],
            "cases":[{k:c[k] for k in ("id","family","split","priority")} for c in p["cases"]],"scopes":scopes}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","reference","output"):
        a.add_argument(key,type=Path)
    a.add_argument("--stage",choices=("regions","layers","matrices","matrix_refine"),default="regions")
    a.add_argument("--parent",type=Path)
    a.add_argument("--decision",type=Path)
    p=a.parse_args()
    write_new(p.output,build(p.packet,p.reference,p.stage,p.parent,p.decision))
