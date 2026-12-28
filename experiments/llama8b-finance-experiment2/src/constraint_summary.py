"""Summarize verified paired outcomes without inferring hidden comprehension."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest, read

OWNERS=("base","finance")
STAGES=("comprehension","recommendation","fact_supplied")


def summarize(packet_path, receipt):
    p=read(packet_path)
    if receipt["packet_sha256"]!=digest(packet_path):
        raise ValueError("Constraint outcomes bind a different frozen study")
    rows=receipt["results"]
    outcomes=defaultdict(dict)
    counts=defaultdict(Counter)
    assertions=defaultdict(list)
    for c in p["tasks"]:
        x=rows.get(c["id"],{})
        if "native" not in x:
            continue
        for m in OWNERS:
            answer=x["native"][m]
            state=answer["classification"]
            if state not in ("correct","incorrect","unresolved_format"):
                raise ValueError(f"Unexpected classification on {c['id']}")
            key=c["family"],c["split"],m
            counts[key][c["stage"],state]+=1
            outcomes[key].setdefault(c["task_id"],{})[c["stage"]]={
                          "status":state,"text":answer["text"],"stop_reason":answer["stop_reason"]}
            if answer["stop_reason"]=="length":
                assertions[key].append(c["id"])
    table=[]
    for key, cases in sorted(outcomes.items()):
        f,split,m=key
        combos=Counter()
        pairs=[]
        for id_,s in sorted(cases.items()):
            if set(s)!=set(STAGES):
                continue
            a,b,c=[s[x]["status"] for x in STAGES]
            combos[a,b,c]+=1
            pairs.append({"scenario":id_,**s})
        table.append({"family":f,"split":split,"owner":m,
                      "counts":{stage:{state:n for (k,state),n in counts[key].items() if k==stage}
                                for stage in STAGES},
                      "paired":[{"factual":a,"recommendation":b,"supplied":c,"n":n}
                                for (a,b,c),n in sorted(combos.items())],
                      "pairs":pairs,"length_caps":assertions[key]})
    return {"job":receipt["job"],"status":receipt["status"],"packet_sha256":receipt["packet_sha256"],
            "cells":table,"basis":"Exact task-key matches. A format failure is unresolved. Separate-prompt behavior does not directly identify internal computation."}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packet","receipt","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    atomic_json(a.output,summarize(a.packet,read(a.receipt)))
