"""Create a reproducible, categorical readback of the Phase A screen."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from design import CANDIDATES
from packet import read
from readback import operator_names, paired, passes_task


def summary(result, index):
    if result["receipt"]["phase"]!="A" or result["decision"]["phase"]!="A":
        raise ValueError("Expected the Phase A readback")
    tasks={q["id"]:q for q in index["tasks"] if q["phase"]=="A"}
    if set(result["cases"])!=set(tasks):
        raise ValueError("Coverage mismatch in the Phase A release")
    category_counts=Counter()
    unavailable=[]
    gate_counts=Counter()
    target_rows=[]
    for key,arms in sorted(result["cases"].items()):
        task=tasks[key]
        for name,a in arms.items():
            if a["reason"]:
                unavailable.append({"task":key,"condition":name,"reason":a["reason"]})
            for row in a["responses"]:
                category_counts[task["kind"],name,row["label"],row["stop"]]+=1
            if name not in ("base_clean","finance_clean","noop","shared_ablation"):
                gate_counts[task["kind"],name,"active" if a["instances"] else "inactive"]+=1
        for profile in CANDIDATES:
            for operation in ("ablate","swap"):
                name,_=operator_names(profile,operation)
                if name not in arms:
                    continue
                candidate=arms[name]
                take={
                    "task":key,"family":task["family"],"kind":task["kind"],
                    "profile":profile,"operation":operation,"active_occurrences":len(candidate["instances"]),
                    "phase_a_task_win":task["kind"]=="behavior" and passes_task(arms,profile,operation),
                }
                for field,arm in (("base","base_clean"),("finance","finance_clean"),("target",name),
                                  ("random_ablation",f"{profile}.random_ablation"),("random_swap",f"{profile}.random_swap"),
                                  ("shared","shared_ablation")):
                    rows=paired(arms,arm)
                    take[field]=[{"seed":k,"label":v["label"],"stop":v["stop"]} for k,v in rows.items()]
                target_rows.append(take)
    return {
        "job":result["receipt"]["job"],
        "tasks_by_kind":dict(Counter(x["kind"] for x in tasks.values())),
        "condition_count":sum(len(r) for r in result["cases"].values()),
        "response_count":sum(category_counts.values()),
        "missing_control_count":len(unavailable),
        "missing_controls":unavailable,
        "category_counts":[dict(zip(("kind","condition","label","stop"),k))|{"n":v}
                           for k,v in sorted(category_counts.items())],
        "coverage_by_condition":[dict(zip(("kind","condition","support"),k))|{"n":v}
                                  for k,v in sorted(gate_counts.items())],
        "decision":result["decision"],"comparison":target_rows,
    }


def write_table(data,path):
    identifiers=("task","family","kind","profile","operation","active_occurrences","phase_a_task_win")
    labels=("base","finance","target","random_ablation","random_swap","shared")
    with path.open("x") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow((*identifiers,*labels))
        for x in data["comparison"]:
            w.writerow([x[k] for k in identifiers]+[
                ",".join(f"{r['seed']}:{r['label']}:{r['stop']}" for r in x[k]) for k in labels])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("public_readback",type=Path)
    p.add_argument("packet_index",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("table",type=Path)
    a=p.parse_args()
    take=summary(read(a.public_readback),read(a.packet_index))
    with a.output.open("x") as f:
        json.dump(take,f,indent=2,ensure_ascii=False)
        f.write("\n")
    write_table(take,a.table)
