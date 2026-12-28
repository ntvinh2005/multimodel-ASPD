"""Exactly replay selected overlap edges on finance and Experiment 1 prompts."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import time

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from audit_task import RUN
from component_circuit import user_content_positions
from discovery_core import antecedent
from freeze_tasks import digest, read
from gpu_task import Experiment
from phase1 import native_parity
from semantic_eval import unchanged
from trace_experiment1 import archive_inputs, output_probe, ranked_parents
from wide_component_graph import exact_edge


def run(a):
    appro=read(a.approval)
    if (appro.get("protocol")!="experiment2-targeted-replay-one-b200" or appro.get("decision")!="APPROVED"
        or appro.get("targets_sha256")!=digest(a.targets) or appro.get("finance_case_sha256")!=digest(a.finance_cases)
        or appro.get("walltime_minutes")!=30 or not appro.get("authorized_by")):
        raise ValueError("Replay requires separate authorization bound to the exact edge plan")
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Requires a single approved B200 allocation")
    started=time.monotonic()
    plan=read(a.targets)["rows"]
    if not plan or len(plan)>16 or {r["study"] for r in plan}!={"finance","experiment1"}:
        raise ValueError("Replay at most sixteen comparison instances with both studies represented")
    _,archive=archive_inputs()
    cases={("experiment1",t["id"],None):t for t in archive}
    cases.update({("finance",t["id"],t["seed"]):t for t in read(a.finance_cases)["cases"]})
    a.out.mkdir()
    exp=Experiment(SimpleNamespace())
    atomic_json(a.out/"parity.json",native_parity(exp))
    rows=[]
    for x in plan:
        if time.monotonic()-started>25*60:
            break
        case=cases[x["study"],x["id"],x.get("seed")]
        view=next(v for v in case["views"] if v["name"]==x["scope"])
        ids=view["ids"]
        positions=user_content_positions(exp.tokens,ids)+list(range(len(case["prefix_ids"]),len(ids)))
        src,dst=tuple(x["source"]),tuple(x["receiver"])
        if not all(n[2] in positions for n in (src,dst)) or not antecedent(exp.sites,src,dst):
            raise ValueError("Requested edge violates actual prompt support scope or causal execution order")
        gates,values=exp.context(ids,positions)
        coefficients=exp.coefficient_rows(gates,values)
        raw,ranks=ranked_parents(exp,dst,ids,positions,gates,coefficients)
        q={**x,"E":{m:raw[m].get(src,0.) for m in exp.models},
           "rank":{m:ranks[m].index(src)+1 if src in ranks[m] else None for m in exp.models},
           "exact_total_dependency":exact_edge({"from":src,"to":dst},exp.models,ids,values,gates,
                                               exp.sites,exp.factors,exp.device),
           "source_output":output_probe(exp,view,[src],gates,case),
           "receiver_output":output_probe(exp,view,[dst],gates,case)}
        rows.append(q)
        atomic_json(a.out/"partial.json",{"rows":rows})
    atomic_json(a.out/"complete.json",{"status":"COMPLETE" if len(rows)==len(plan) else "PARTIAL_BUDGET_STOP",
        "rows":rows,"effective_weights":unchanged(exp.models,RUN),
        "interpretation":"Total frozen-support dependence and exact output effects. The plan predates these outcomes."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("targets","finance_cases","approval","out"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
