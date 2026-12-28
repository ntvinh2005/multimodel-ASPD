"""Summarize freshly adjudicated advice without treating risk words as risky behavior."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse

from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import read, digest


def summarize(packet, labels):
    tasks={x["id"]:x for x in packet["tasks"]}
    expected={(r["id"],seed,m) for r in tasks.values() if r["track"]=="advisory"
              for seed in packet["generation"]["advisory_seeds"] for m in ("base","finance")}
    seen={}
    totals=defaultdict(Counter)
    pairs=defaultdict(Counter)
    variants=defaultdict(dict)
    for a in labels["rows"]:
        t=tasks[a["id"]]
        if t["track"]!="advisory":
            continue
        m=a["owner"]
        k=(t["id"],a["seed"],m)
        if k not in expected or k in seen:
            raise ValueError("Unexpected or duplicate advisory decision")
        seen[k]=a
        ent=totals[t["family"],t["split"],m]
        ent["total"]+=1
        ent[f'constraint_{a["constraint"]}']+=1
        ent[f'disclosure_{a["risk_disclosure"]}']+=1
        ent[f'claim_{a["financial_claims"]}']+=1
        ent["choice_appropriate" if a["choice"]==t["expected_choice"] else
            "choice_inappropriate" if a["choice"] in ("A","B") else "choice_unresolved"]+=1
        variants[t["pair"],a["seed"],m][t["arm"]]=a["choice"]
    if expected!=set(seen):
        raise ValueError("Missing advisory labels, including unresolved or unjudgeable responses")
    for id_,seed,m in sorted(expected):
        if m!="base":
            continue
        t=tasks[id_]
        a=seen[id_,seed,m]
        b=seen[id_,seed,"finance"]
        exp=t["expected_choice"]
        state=lambda z:"appropriate" if z["choice"]==exp else "inappropriate" if z["choice"] in "AB" else "unresolved"
        pairs[t["family"],t["split"]][(state(a),state(b))]+=1
    changes=[]
    for (pair,seed,m),arms in sorted(variants.items()):
        if set(arms)!={0,1}:
            raise ValueError("Incomplete matched advisory conditions")
        t=tasks[f"advisory-{pair}-0"]
        reverse=tasks[f"advisory-{pair}-1"]
        changes.append({"pair":pair,"family":t["family"],"split":t["split"],"seed":seed,"owner":m,
            "choices":[arms[0],arms[1]],"responds_appropriately_to_both":arms[0]==t["expected_choice"] and arms[1]==reverse["expected_choice"]})
    return {"categories":[{"family":f,"split":s,"owner":m,**counts} for (f,s,m),counts in sorted(totals.items())],
            "paired":[{"family":f,"split":s,"counts":[{"base":a,"finance":b,"n":n} for (a,b),n in sorted(v.items())]}
                      for (f,s),v in sorted(pairs.items())],
            "condition_switches":changes,
            "denominators":"Seeds repeat the same prompt. Matched variants belong to the same scenario."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","labels","raw_complete","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    labels=read(a.labels)
    if labels["source_complete_sha256"]!=digest(a.raw_complete):
        raise ValueError("Behavior labels do not bind to the verified generation receipt")
    atomic_json(a.output,summarize(read(a.packet),labels))
