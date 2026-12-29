"""Trace bounded operand dependencies into supported transit coalitions."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.core import matrix_stage, sequence_edge
from experiments.toy_distributed_v1.run import load_json

from .edits import encoded, make_cube, view
from .run import convert, load_setup, ranks, stable_rank


def restore(case):
    case["cells"] = {k: tuple(torch.tensor(a) for a in d) for k,d in case["cells"].items()}
    return case


def propose(cube, targets, positions, depth):
    proposals = []
    for target in targets:
        if matrix_stage(tuple(target[:2])) == 0:
            continue
        total, candidate = Counter(), {}
        for off in (8,10):
            scores, edges = ranks(cube,[target],positions,off)
            total.update(scores)
            candidate.update(edges)
        for position in positions:
            subset = Counter({k:v for k,v in total.items() if k[3]==position})
            used = stable_rank(subset,2 if depth==1 else 1)
            proposals.extend({**candidate[k],"depth":depth} for k in used)
    return proposals


def probe(cube, edge, state):
    arm = view(cube,state)
    a,b = edge["source"],edge["target"]
    info = sequence_edge(arm.tap,arm.comps,arm.gates["ER"],tuple(a[:2]),tuple(b[:2]),a[2],b[2],
                         arm.tokens["ER"],b[3],source_positions=[a[3]])
    return dict(first_order=info["first_order_context"].tolist(),finite=info["finite_effect"].tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","discovery","main","prefix","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    main_result=load_json(a.main/"result.json")
    assert sha256(a.discovery/"plan.json")==main_result["manifest"]["plan_sha256"]
    eligible=[r for r in main_result["rows"] if r["group"]=="local"
              and all(flag["transit_detection"] for flag in r["roles"].values())]
    before={r["digit"]:restore(r) for r in load_json(a.discovery/"inputs.json")}
    after_path=a.prefix/"inputs.json"
    after_result=load_json(a.prefix/"result.json")
    assert sha256(after_path)==after_result["manifest"]["inputs_sha256"]
    after={r["digit"]:restore(r) for r in load_json(after_path)}
    world,enc,state,comps,_,_,_,manifest=load_setup(a)
    import data

    rows=[]
    for r in eligible:
        model,digit=r["model"],r["digit"]
        plan=main_result["plans"][str(model)]
        transit=plan["positions"][str(digit)]["local"]["group"]
        probe_positions=(data.dpos(digit),data.epos(digit))
        receivers=[n for n in transit if n[3]==probe_positions[1] and n[:2]==[plan["receiver"][0][0],"k_proj"]]
        if not receivers:
            receivers=[n for n in transit if n[3]==probe_positions[1]]
        choice=receivers[:2]
        before_cube=make_cube(model,world,comps,encoded(data,world,enc,state,before[digit]))
        first=propose(before_cube,choice,probe_positions,1)
        second=propose(before_cube,sorted({tuple(row["source"]) for row in first})[:4],probe_positions,2)
        # Edge rankings are fixed from the original discovery cubes before these held-out forwards.
        after_cube=make_cube(model,world,comps,encoded(data,world,enc,state,after[digit]))
        receipts=[]
        for edge in (*first,*second):
            measured={key:probe(after_cube,edge,key) for key in ("c0s8","c0s9","c0s10","c1s8","c1s9","c1s10")}
            receipts.append(dict(**edge,states=measured))
        rows.append(dict(model=model,digit=digit,targets=choice,edges=receipts))
        print("operand parents",model,digit,len(receipts),flush=True)
    manifest.update(discovery_plan_sha256=sha256(a.discovery/"plan.json"),heldout_inputs_sha256=sha256(after_path),
                    implementation_sha256=sha256(Path(__file__)))
    write_json(a.out,convert(dict(manifest=manifest,rows=rows)))


if __name__=="__main__":
    main()
