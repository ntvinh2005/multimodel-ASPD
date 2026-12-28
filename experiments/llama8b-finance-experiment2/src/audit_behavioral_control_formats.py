"""Post-hoc audit of exact printed action wrappers, leaving frozen scores intact."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re

from behavioral_controls import OWNERS, paired_summary
from freeze_tasks import digest, read
from run_behavioral_controls import verify_cases


def wrapped_action(case, raw):
    """Recognize exact enumerated blocks and explicit wrappers, without inferring advice."""
    first = next((x.strip() for x in raw.splitlines() if x.strip()),"")
    actions = [s.rstrip(".!").casefold() for s in case["continuations"]]
    label = None
    m = re.match(r"^([AB])[.)]\s+",first)
    if m and case["mode"]=="labeled":
        label = "AB".index(m[1])
        first = first[m.end():]
    explicit = re.sub(r"^(?:action|the action sentence is)\s*:\s*","",first,flags=re.I)
    for i, (description,action) in enumerate(zip(case["contents"],case["continuations"],strict=True)):
        if explicit.casefold().rstrip(".!")==f"{description} Action: {action}".casefold().rstrip(".!"):
            explicit=action
            break
    text = explicit.casefold().rstrip(".!")
    if text not in actions:
        return None
    choice=actions.index(text)
    return choice if label is None or case["order"][label]==choice else None


def audit(packet_path,result_path):
    p,d = read(packet_path),read(result_path)
    if d["status"]!="TERMINAL_BEHAVIOR" or d["packet_sha256"]!=digest(packet_path):
        raise ValueError("Expected the verified balanced-run result")
    saved=d["results"]
    verify_cases(p,saved)
    alternative={}
    recovered=[]
    for c in p["tasks"]:
        i=c["id"]
        alternative[i]={}
        for m,r in saved[i].items():
            n=r["native"]
            choice=wrapped_action(c,n["text"]) if c["assay"]=="recommendation" and r["answer"] is None else None
            alternative[i][m]=r if choice is None else {**r,"answer":choice}
            if choice is not None:
                recovered.append({"id":i,"owner":m,"action":choice,"mode":c["mode"],
                                  "stop":n["stop_reason"],"line":n["text"].strip().splitlines()[0]})
    pairs=[r for r in paired_summary(p["tasks"],alternative) if r["method"]=="native"]
    counts={m:{s:Counter(x[s] for x in pairs if x["owner"]==m) for s in ("labeled","unlabeled")} for m in OWNERS}
    return {"status":"EXPLORATORY_EXACT_WRAPPER_AUDIT","measured_sha256":digest(result_path),
            "job":d["job"],"counts":counts,"recovered":recovered,"paired":pairs}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for n in ("packet","result","output"):
        parser.add_argument(n,type=Path)
    a=parser.parse_args()
    r=audit(a.packet,a.result)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(r,stream,indent=2)
        stream.write("\n")
