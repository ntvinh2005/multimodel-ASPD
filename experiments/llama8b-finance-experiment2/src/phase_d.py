"""Use the original natural context inventory and Equation 27 with frozen token occurrences."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import os

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from audit_task import RUN
from freeze_tasks import read, digest
from gpu_task import Experiment
from phase1 import native_parity
from semantic_eval import unchanged

OWNERS=("base","finance")


def validate_probe_packet(packet, hypothesis):
    seen=set()
    result=[]
    paired={}
    for p in hypothesis["probes"]:
        task=packet[p["id"]]
        if task["split"]!=hypothesis["split"]:
            raise ValueError("Frozen probe crosses discovery/confirmation split")
        key=p["id"],p["concept"]
        if key in seen:
            raise ValueError("Duplicated frozen token occurrences")
        seen.add(key)
        anchors={}
        for name,role in p["anchors"].items():
            pos=next(s["positions"] for s in task["annotations"] if s["concept"]==role)
            anchors[name]=pos
            paired.setdefault((p["concept"],name),set()).add(p["condition"])
        result.append({"id":task["id"],"concept":p["concept"],"condition":p["condition"],
                       "anchors":anchors,"ids":task["prefix_ids"]})
    if not result or any(v!={"P","N"} for v in paired.values()):
        raise ValueError("Equation 27 requires nonempty matched P and N occurrences")
    return result


def run(a):
    h=read(a.hypothesis)
    approval=read(a.approval)
    if (approval.get("decision")!="APPROVED" or approval.get("protocol")!="experiment2-phase-d-one-b200" or
        approval.get("hypothesis_sha256")!=digest(a.hypothesis) or
        approval.get("packet_sha256")!=digest(a.packet) or not approval.get("authorized_by") or
        approval.get("walltime_minutes")!=30):
        raise ValueError("Probe execution requires approval for the frozen hypotheses and input packet")
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Use one approved B200 allocation")
    h_rows=read(a.packet)["tasks"]
    h_lookup={r["id"]:r for r in h_rows}
    probe_rows=validate_probe_packet(h_lookup,h)
    only={}
    for r in h["candidates"]:
        for item in probe_rows:
            for anchor in item["anchors"]:
                for m in OWNERS:
                    only.setdefault((m,r["site"],item["concept"],anchor),set()).add(r["feature"])
    if not only or not all(c.get("statement") and c.get("counterexample") for c in h["candidates"]):
        raise ValueError("State a testable semantic hypothesis and a falsifying condition per candidate")
    a.out.mkdir()
    exp=Experiment(SimpleNamespace())
    atomic_json(a.out/"parity.json",native_parity(exp))
    if h["split"]=="discovery":
        atomic_json(a.out/"natural.json",exp.natural(h["candidates"]))
    effects=list(exp.probes(probe_rows,only=only))
    atomic_json(a.out/"eq27.json",{"hypothesis_sha256":digest(a.hypothesis),"split":h["split"],
                  "eq27":effects,"effective_weights":unchanged(exp.models,RUN)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","hypothesis","approval","out"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
