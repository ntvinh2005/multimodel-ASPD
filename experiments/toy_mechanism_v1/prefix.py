"""Localize carry–transit interactions upstream of the answer query."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import matrix_stage
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank, direction_controls

from .cases import cubes
from .edits import bank_group, contrast, encoded, make_cube, operator_receipt, view
from .routing import measure_routing
from .run import MODELS, STUDY, convert, exclude_past, finite_probe, load_setup, ranks, stable_rank
from .stats import draws, summary


def known_groups(plan):
    partition = defaultdict(set)
    for key in ("A","source"):
        for node in plan[key]:
            partition[tuple(node[:2])].add(tuple(node))
    return [sorted(nodes) for nodes in partition.values() if len(nodes)>=2]


def get_read(arm, shape):
    return {j:arm.inputs["ER"][j][:,s.token].float()@s.v.T for j,s in shape.items()}


def gates(arm, shape):
    return {j:arm.gates["ER"][arm.tap.site_of[j[1]]][:,s.token,s.ids] for j,s in shape.items()}


def effects(cube, group, receiver, off, associations):
    keys = ("c0s9","c1s9",f"c0s{off}",f"c1s{off}")
    base = view(cube,keys[0])
    S, R = (bank_group(base,n)[0] for n in (group,receiver))
    R_clean = clean_coeff(base,R)
    base_read, base_gate = get_read(base,S), gates(base,S)
    norm = unit_random(S, 681201 + cube.tap.n)
    rnorm = unit_random(R, 71103 + cube.tap.n)
    irrelevance, random, receipt = direction_controls(S,base,associations,[tuple(n[:3]) for n in (*group,*receiver)])
    values = defaultdict(list)
    for t in keys:
        cell = view(cube,t)
        read, live = get_read(cell,S), gates(cell,S)
        delta = {j:(read[j]-base_read[j])*base_gate[j] for j in S}
        gate_delta = {j:base_read[j]*(live[j].float()-base_gate[j].float()) for j in S}
        neutral_read = {j:(base_read[j]-read[j])*live[j] for j in S}
        neutral_gate = {j:read[j]*(base_gate[j].float()-live[j].float()) for j in S}
        score, r = run_edit(base,inject=(bank(S,delta),),capture=R)
        series = dict(native=cell.score(cell.clean["ER"]), replay=score,
                      read_clamp=run_edit(cell,inject=(bank(S,neutral_read),))[0],
                      gate_clamp=run_edit(cell,inject=(bank(S,neutral_gate),))[0],
                      gate_replay=run_edit(base,inject=(bank(S,gate_delta),))[0],
                      norm=run_edit(base,inject=(bank(S,delta,norm),))[0],
                      irrelevant=run_edit(base,inject=(bank(S,delta,irrelevance),))[0],
                      learned_random=run_edit(base,inject=(bank(S,delta,random[0]),))[0],
                      stopped=run_edit(base,inject=(bank(S,delta),),clamp=(bank(R,R_clean),))[0],
                      restoration=run_edit(base,clamp=(bank(R,r),))[0],
                      restore_norm=run_edit(base,clamp=(bank(R,r,rnorm),))[0])
        for k,v in series.items():
            values[k].append(v)
    mixed = {name:contrast(v,1) for name,v in values.items()}
    mixed["read_blocked"]=mixed["native"]-mixed["read_clamp"]
    mixed["gate_blocked"]=mixed["native"]-mixed["gate_clamp"]
    mixed["receiver_blocked"]=mixed["replay"]-mixed["stopped"]
    sign_trials=dict(read_block=mixed["read_blocked"]-.20*mixed["native"],
                     replay=mixed["replay"]-.10*mixed["native"], gate=mixed["replay"]-np.abs(mixed["gate_replay"]),
                     norm=mixed["replay"]-mixed["norm"], irrelevant=mixed["replay"]-mixed["irrelevant"],
                     learned=mixed["replay"]-mixed["learned_random"],
                     receiver=mixed["receiver_blocked"]-.20*mixed["replay"],
                     restored=mixed["restoration"], restore_control=mixed["restoration"]-mixed["restore_norm"])
    return mixed, sign_trials, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","discovery","main","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    sealed = a.discovery/"plan.json"
    base = load_json(sealed)
    assert base["manifest"]["smoke"]==a.smoke
    verify = load_json(a.main/"result.json")
    assert verify["manifest"]["plan_sha256"] == sha256(sealed)
    excluded,sources = exclude_past()
    for path, manifest in ((a.discovery/"inputs.json",base["manifest"]),(a.main/"inputs.json",verify["manifest"])):
        assert sha256(path) == manifest["inputs_sha256"]
        excluded.update(excluded_input_ids(load_json(path)))
    world, enc, state, comps, _, association, _, receipt = load_setup(a)
    import data

    models = (10,) if a.smoke else MODELS
    routing_models = {r["model"] for r in verify["rows"] if r["group"]=="local"
                      and all(c["attention_localization"] for c in r["roles"].values())}
    candidates = load_json(a.discovery/"inputs.json")
    for case in candidates:
        case["cells"] = {k:tuple(torch.tensor(i) for i in pair) for k,pair in case["cells"].items()}
    encodings = {c["digit"]:encoded(data,world,enc,state,c) for c in candidates}
    plans = {}
    for model in models:
        plan = base["plans"][str(model)]
        cube_set = {digit:make_cube(model,world,comps,e) for digit,e in encodings.items()}
        options = []
        for nodes in known_groups(plan):
            trials = [effects(cube,nodes,plan["receiver"],off,association["carry_propagation"])[0]
                      for cube in cube_set.values() for off in (8,10)]
            scores = [float(min(t["replay"].mean(),2*t["receiver_blocked"].mean(),t["read_blocked"].mean()))
                      for t in trials]
            options.append(dict(nodes=nodes,score=min(scores),scores=scores))
        if not options:
            plans[str(model)] = dict(group=[],proposals=[])
            continue
        winner = max(options,key=lambda q:q["score"])
        upstream, edges = Counter(), {}
        ranked = sorted(plan["A"],key=lambda n:-matrix_stage(tuple(n[:2])))[:3]
        for target in ranked:
            scores, directed = ranks(cube_set[2],[target], [data.dpos(1),data.epos(1)])
            upstream.update(scores)
            edges.update(directed)
        prefix_edges, prefix_detail = ranks(cube_set[2],plan["receiver"],[data.epos(1)],10)
        plans[str(model)] = dict(group=winner["nodes"],score=winner["score"],proposals=options,
                                 operand_edges=[edges[n] for n in stable_rank(upstream,14)],
                                 prefix_edges=[prefix_detail[n] for n in winner["nodes"] if n in prefix_edges],
                                 receiver=plan["receiver"],carry=plan["A"])
        print("prefix discovery",model,winner["nodes"][0][:2],winner["score"],flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    planfile=a.out/"plan.json"
    write_json(planfile,convert(dict(plans=plans,main_plan_sha256=sha256(sealed),
                                    protocol_sha256=sha256(STUDY/"PREFIX.md"))))
    planfile.chmod(0o444)
    known=sha256(planfile)
    rows, inputs = [], []
    for digit in (2,3,4,5):
        case = cubes(data,8 if a.smoke else 48,digit,"confirmation",166814+digit,excluded,shams=False)
        inputs.append(convert(case))
        excluded.update(i for row in case["input_ids"] for i in row)
        table = encoded(data,world,enc,state,case)
        bootstrap = draws(case["source_changed_d"].numpy())
        for model in models:
            plan = plans[str(model)]
            if not plan["group"]:
                continue
            cube = make_cube(model,world,comps,table)
            for off in (8,10):
                raw, criteria, controls = effects(cube,plan["group"],plan["receiver"],off,association["carry_propagation"])
                estimates = {k:summary(x,bootstrap) for k,x in raw.items()}
                bounds = {k:summary(x,bootstrap) for k,x in criteria.items()}
                row=dict(model=model,digit=digit,off=off,estimates=estimates,bounds=bounds,
                         validated=all(r["ci95"][0]>0 for r in bounds.values()), controls=controls,
                         operators=operator_receipt(cube,plan["group"],"c1s9",f"c1s{off}"),
                         operand_to_A=finite_probe(cube,[edge["source"] for edge in plan["operand_edges"]],
                                                  plan["carry"],plan["operand_edges"],1),
                         prefix_to_receiver=finite_probe(cube,plan["group"],plan["receiver"],plan["prefix_edges"],1))
                routing = measure_routing(cube,base["plans"][str(model)],digit,off,bootstrap) if model in routing_models else {}
                if routing:
                    row["routing"] = {k:v for k,v in routing.items() if k not in ("raw","finite")}
                path = a.out/f"M{model}_digit{digit}_off{off}.json"
                write_json(path,convert(dict(**row,raw=raw,criteria=criteria,routing_raw=routing)))
                rows.append(dict(**row,raw_file=path.name,raw_sha256=sha256(path)))
                print("prefix confirmation",model,digit,off,row["validated"],flush=True)
    assert sha256(planfile)==known
    write_json(a.out/"inputs.json",inputs)
    receipt.update(smoke=a.smoke,plan_sha256=known,inputs_sha256=sha256(a.out/"inputs.json"),exclusions=sources)
    write_json(a.out/"result.json",convert(dict(manifest=receipt,plans=plans,rows=rows)))


if __name__=="__main__":
    main()
