"""Render a verified targeted tracing inventory using saved ASPD interventions."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from constraint_consolidation import comparison, component
from freeze_tasks import digest, read
from targeted_finance_trace import OWNERS


def preference(scores):
    a,b=scores
    return "tie" if a[1]==b[1] else 0 if a[1]>b[1] else 1


def motion(case, output):
    result={}
    for owner in OWNERS:
        q=output[owner][case["assay"]]
        result[owner]={
            "clean":preference(q["ablation"]["clean"]),
            "ablation":preference(q["ablation"]["ablated"]),
            "replacement":preference(q["replacement"]["ablated"]),
        }
    return result


def token_name(case, n):
    return f'{component(n)} at {case["tokens"][n[2]]!r} @{n[2]}'


def describe_root(case, graph, root):
    name=root["root"]
    metrics=comparison({**case,"stage":case["assay"]},root["output"])
    exact=[]
    for e in graph["edges"]:
        if name in (e["from"],e["to"]) and "exact_total_dependency" in e:
            exact.append({"source":token_name(case,e["from"]),"receiver":token_name(case,e["to"]),
                "exact":e["exact_total_dependency"],"signed":e["owners"]})
    ctrls=[{"motion":motion(case,r["output"]),
            "effects":comparison({**case,"stage":case["assay"]},r["output"])}
           for r in root["matched_controls"]]
    return {"node":name,"label":token_name(case,name),
            "nominated_by":[m for m in OWNERS if name in graph["roots"][m]],
            "effects":metrics,"motion":motion(case,root["output"]),"neighbors":exact,"controls":ctrls,
            "receiver_cancellation":root.get("source_swap_receiver_cancellation")}


def summarize(packet_path, result_path):
    p,result=read(packet_path),read(result_path)
    if (result["status"]!="TERMINAL" or result["packet_sha256"]!=digest(packet_path) or
        set(result["transfer"])!={c["id"] for c in p["tasks"]} or
        set(result["graphs"])!={c["id"] for c in p["tasks"] if c["graph"]}):
        raise ValueError("Expected a complete verified trace on the frozen packet")
    rows=[]
    for c in p["tasks"]:
        id_=c["id"]
        transfer=result["transfer"][id_]
        active=[]
        for item in transfer["interventions"]:
            if item["active"]:
                active.append({k:v for k,v in item.items() if k!="output"} | {
                    "label":token_name(c,item["node"]),
                    "effects":comparison({**c,"stage":c["assay"]},item["output"]),
                    "motion":motion(c,item["output"])})
        row={"id":id_,"family":c["family"],"assay":c["assay"],"continuations":c["continuations"],
             "expected_index":c["expected_index"],"key":c["continuations"][c["expected_index"]],
             "baseline":transfer["baseline"],
             "preferred":{m:preference(z) for m,z in transfer["baseline"].items()},
             "transfer":active,"transfer_candidates":len(transfer["interventions"])}
        if id_ in result["graphs"]:
            g=result["graphs"][id_]
            topo=Counter("both" if all(e["owners"][m]["rank"] is not None for m in OWNERS) else
                         "base" if e["owners"]["base"]["rank"] is not None else
                         "finance" if e["owners"]["finance"]["rank"] is not None else "tested_unranked"
                         for e in g["edges"])
            row.update(ranked_membership=topo,exact_edges=sum("exact_total_dependency" in e for e in g["edges"]),
                       roots=[describe_root(c,g,r) for r in g["causal"]])
        rows.append(row)
    return {"job":result["job"],"packet_sha256":digest(packet_path),"result_sha256":digest(result_path),
            "cases":rows,"eq27":result["eq27"],"historical_matches":result["historical_matches"]}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("packet","result","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    data=summarize(a.packet,a.result)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
