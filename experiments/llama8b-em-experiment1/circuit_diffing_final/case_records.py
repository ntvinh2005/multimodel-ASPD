"""Build case records using the archived task packet and retained exact edges."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


OWNERS=("base","finance")
SNAP="383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"
DIRECTORY={
    "early":("L15 V / PRE 764 @30","I","Early value signal"),
    "gate":("L14 GATE / MID 2418 @46","list","Pre-SiLU MLP direction"),
    "down":("L14 DOWN / MID 2418 @46","list","MLP residual write"),
    "v":("L18 V / PRE 1545 @46","list","Supplies value content"),
    "k":("L18 K / PRE 1545 @46","list","Routes attention · Q29 / KV7"),
    "o":("L18 O / MID 2418 @48","?","Writes attention result"),
    "parallel":("L18 O / MID 5649 @48","?","Parallel residual write"),
    "late":("L19 O / MID 4488 @48","?","Later attention write"),
    "g1975":("L19 GATE / MID 1975 @48","?","Task-sensitive gate candidate"),
    "g4024":("L19 GATE / MID 4024 @48","?","Later MLP gate"),
}
DIRECTORY_LINKS=(("gate","v"),("down","v"),("v","o"),("k","o"),("early","o"),("early","parallel"),
                 ("o","late"),("parallel","late"),("late","g1975"),("late","g4024"))


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def directory_edges(path):
    lookup={(DIRECTORY[a][0],DIRECTORY[b][0]):(a,b) for a,b in DIRECTORY_LINKS}
    result={}
    for r in csv.DictReader(path.open(),delimiter="\t"):
        key=lookup.get((r["source"],r["receiver"]))
        if key is None or not r["exact"]:
            continue
        group=result.setdefault(key,{})
        if r["owner"] in group:
            raise ValueError("Multiple exact Directory records for the same owner and occurrence")
        group[r["owner"]]={"E":float(r["E"]),"exact":float(r["exact"]),"job":r["receipt"],
                           "rank":int(r["rank"]) if r["rank"] else None}
    if set(result)!=set(DIRECTORY_LINKS) or any(set(v)!=set(OWNERS) for v in result.values()):
        raise ValueError("Incomplete retained Directory circuit")
    return [{"source":a,"receiver":b,"owners":o} for (a,b),o in result.items()]


def get_records(package, private):
    packet=package/"artifacts"/"TASK_PACKET.json"
    directory=package.parent/"finance-task-breadth.yQtPp77c"/"breadth-run"/"screen-c-team-directory.json"
    edges=package.parent/"pre1545-native-recovery.jsfnF5ya"/"edges.tsv"
    d=read(directory)
    tasks=read(packet)
    if d["snapshot"]!=SNAP or d["prompt"]!=tasks["c-team-directory"]["prompt"]:
        raise ValueError("Directory generator uses a different checkpoint or prompt")
    result={}
    for k,row in tasks.items():
        concrete={m:d["responses"][m][0] for m in OWNERS} if k=="c-team-directory" else row["native"]
        result[k]={"prompt":row["prompt"],"spans":row["spans"],"native":{}}
        for m,r in concrete.items():
            if not r.get("text"):
                raise ValueError("The native response text is missing")
            native={"stop":r["stop"],"sample":r.get("sample"),
                    "sha256":hashlib.sha256(r["text"].encode()).hexdigest()}
            if private:
                native["text"]=r["text"]
                native["token_ids"]=r.get("token_ids",r.get("tokens"))
            result[k]["native"][m]=native
        if k=="c-team-directory":
            result[k]["authored"]={v:x["text"] for v,x in row["authored"].items()}
            result[k]["nodes"]=DIRECTORY
            result[k]["edges"]=directory_edges(edges)
            result[k]["generation_job"]="57012459"
        else:
            result[k]["generation_job"]=str(row["job"])
    return {"snapshot":SNAP,"tasks":result,"sha256":{"task_packet":digest(packet),"directory_generations":digest(directory),
                                                     "directory_edges":digest(edges)}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--private",action="store_true")
    a=p.parse_args()
    with a.output.open("x") as f:
        json.dump(get_records(a.package,a.private),f,ensure_ascii=False)
        f.write("\n")
