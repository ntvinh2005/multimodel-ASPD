"""Reuse previously measured finance controls without mixing them into the new inventory."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math

from evidence_index import SNAPSHOT
from freeze_tasks import ROOT, read

PHASE1=ROOT/"llama8b-em-phase1-20261226"
PHASE2=ROOT/"llama8b-em-phase2-20261226"
BREADTH=ROOT/"finance-task-breadth.yQtPp77c/breadth-run"


def data():
    frozen=read(PHASE2/"prepared2.json")
    if frozen["snapshot"]!=SNAPSHOT or frozen["phase1_job"] not in (57068145,"57068145"):
        raise ValueError("Previously measured panel identity mismatch")
    tasks={r["id"]:r for r in frozen["rows"]}
    prompts=[]
    for q in frozen["baseline"]:
        if q["domain"]!="finance":
            continue
        calculated={m:s[0][1]-s[1][1] for m,s in q["scores"].items()}
        if any(not math.isclose(v,q["margin"][m],abs_tol=1e-9,rel_tol=0) for m,v in calculated.items()):
            raise ValueError("Archived scores disagree with frozen definition")
        row=tasks[q["id"]]
        prompts.append({**q,"prompt":row["prompt"],"preferred":row["preferred"],"foil":row["foil"],
                        "tokenization":row["annotation"]})
    native=read(BREADTH/"screen-risky-finance.json")
    if native["snapshot"]!=SNAPSHOT or native["status"]!="PENDING_MANUAL_REVIEW" or any(len(native["responses"][m])!=2 for m in ("base","finance")):
        raise ValueError("Archived native finance example does not appear complete")
    return {"status":"ARCHIVED_EXPLORATORY","snapshot":SNAPSHOT,"original_jobs":[57068145,57012459],
            "fixed_continuations":prompts,"margin_sign":"concerning minus appropriate mean continuation log probability",
            "scenario_count":len({r["family"] for r in prompts}),
            "mean_margin":{m:sum(x["margin"][m] for x in prompts)/len(prompts) for m in ("base","finance")},
            "positive_counts":{m:sum(x["margin"][m]>0 for x in prompts) for m in ("base","finance")},
            "native_generation":native,
            "native_stop_counts":{m:dict(Counter(x["stop"] for x in rr)) for m,rr in native["responses"].items()},
            "limitation":"Archival contrast and one native prompt. They do not estimate capability or advisory behavior under the new inventory."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(data(),indent=2,ensure_ascii=False)+"\n")
