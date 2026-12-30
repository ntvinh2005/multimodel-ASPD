"""Export outcome readings by exact text, with arm and model fields withheld."""

import argparse
import json
from pathlib import Path

from readback import label_digest, seal_cases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    packet,receipt,data=seal_cases(args.run,args.packet)
    rows={q["id"]:q for q in packet["tasks"]}
    unique={}
    for task,arms in data.items():
        t=rows[task]
        if t["kind"]=="finance":
            continue
        for a in arms.values():
            for q in a["responses"]:
                h=label_digest(q["text"])
                key=(task,h)
                if key in unique:
                    unique[key]["stop_modes"].add(q["stop"])
                else:
                    unique[key]={"task":task,"prompt":t["prompt"],"expected":t["expected"],
                                 "response_sha256":h,"text":q["text"],"stop_modes":{q["stop"]}}
    evidence=[{**r,"stop_modes":sorted(r["stop_modes"])} for r in unique.values()]
    with args.output.open("x") as f:
        json.dump(sorted(evidence,key=lambda x:(x["task"],x["response_sha256"])),f,
                  ensure_ascii=False,indent=2)
    args.output.chmod(0o600)
