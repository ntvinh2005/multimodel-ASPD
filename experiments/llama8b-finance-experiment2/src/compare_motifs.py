"""Join exact physical dependencies by endpoints and original causal scope."""
from collections import defaultdict
from pathlib import Path
import argparse
import json

from freeze_tasks import ROOT, read


def pairs(folder,meta,scope):
    for file in sorted(folder.glob("*.json")):
        if "-prompt" not in file.stem and scope=="prompt":
            continue
        if scope!="prompt" and not file.stem.endswith(scope):
            continue
        v=read(file)
        view=v.get("view",v)
        if view.get("name")!=scope or view.get("completion")!="COMPLETE":
            continue
        context=v.get("task",file.stem[:-len(scope)-1])
        family=meta.get(file.stem[:-len(scope)-1],{}).get("family",context)
        for e in view["edges"]:
            if "exact_total_dependency" not in e:
                continue
            j,k=e["from"],e["to"]
            yield (tuple(j[:2]),tuple(k[:2])), {
                "context":context,"family":family,"scope":scope,"source":j,"receiver":k,
                "tokens":[view["tokens"][j[2]],view["tokens"][k[2]]],"edge":e}


def run(finance, out):
    rec=read(finance/"complete.json")
    if rec["status"] not in ("COMPLETE_BOUNDED_DISCOVERY","PARTIAL_BUDGET_STOP"):
        raise ValueError("No measured finance trace to compare")
    cases={f'{q["id"]}-{q["seed"]}':q for q in read(finance/"cases.json")["cases"]}
    history=ROOT/"llama8b-em-experiment1/artifacts/trace-57219565"
    if rec["effective_weights"]!=read(history/"status.json")["effective_weights_after"]:
        raise ValueError("Comparisons require original physical component identities")
    left=defaultdict(list); right=defaultdict(list)
    for scope in ("prompt","common_first_divergence","before_finance_recommendation","before_base_recommendation"):
        for key,r in pairs(finance,cases,scope):
            left[scope,key].append(r)
    for scope in ("prompt","pre_divergence","before_behavior_finance"):
        for key,r in pairs(history,{},scope):
            right[scope,key].append(r)
    by_scope={"prompt":"prompt","common_first_divergence":"pre_divergence",
              "before_finance_recommendation":"before_behavior_finance"}
    recurrent=[{"scope":scope,"endpoint":key,"contexts":xs} for (scope,key),xs in left.items()
               if len({x["family"] for x in xs})>1]
    overlap=[{"scope":scope,"endpoint":key,"finance":xs,"experiment1":right[by_scope[scope],key]}
             for (scope,key),xs in left.items() if scope in by_scope and (by_scope[scope],key) in right]
    out.write_text(json.dumps({"finance_recurrence":recurrent,"experiment1_overlap":overlap,
        "coverage":rec["status"],"interpretation":"Matched endpoints are hypotheses for function. A missing edge may be untested. Use frozen targeted replay before interpreting."},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("finance",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.finance,a.output)
