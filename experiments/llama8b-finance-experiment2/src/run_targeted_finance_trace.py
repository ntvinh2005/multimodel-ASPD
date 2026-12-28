"""Bounded targeted trace using the published ASPD graph and intervention tools."""
from argparse import ArgumentParser
from collections import defaultdict
import math
import os
from pathlib import Path
from types import SimpleNamespace
import time

from freeze_tasks import digest, read
from targeted_finance_trace import OWNERS, PROTOCOL, eight_family_matches


def authorize(packet_path, approval_path):
    p,a=read(packet_path),read(approval_path)
    required={"protocol":PROTOCOL,"packet_sha256":digest(packet_path),"decision":"APPROVED",
              "gpus":1,"gpu_type":"B200","cpus":12,"memory_gib":96,"walltime_minutes":30}
    if (p["status"]!="FROZEN_UNMEASURED" or not a.get("authorized_by") or
        any(a.get(k)!=v for k,v in required.items())):
        raise ValueError("A new scoped authorization is required for targeted tracing")
    return p


def nominations(cases, graphs):
    """Retain each owner's first exact-tested root at a predeclared cue."""
    from advisory_trace_run import spans_by_role

    rows={}
    for c in cases:
        g=graphs.get(c["id"])
        if g is None:
            continue
        controls=spans_by_role(c)
        tested={tuple(x["root"]) for x in g["causal"]}
        for m in OWNERS:
            for n in g["roots"][m]:
                cue=[s for s in controls.values() if n[2] in s["positions"]]
                if tuple(n) not in tested or not cue:
                    continue
                s=min(cue,key=lambda x:len(x["positions"]))
                r=s["concept"]
                key=c["family"],c["assay"],r,m
                rows.setdefault(key,{"family":c["family"],"assay":c["assay"],"node":n,
                    "role":r,"nominated_by":m,"source":c["id"],"cue_text":s["text"],
                    "cue_width":len(s["positions"]),"offset":s["positions"].index(n[2]),
                    "token_id":c["prefix_ids"][n[2]]})
    # The exact forward intervention is paired across owners. Only duplicate
    # nominations of the same physical operator and cue are collapsed.
    distinct={}
    for x in rows.values():
        key=(x["family"],x["assay"],x["role"],*x["node"][:2])
        distinct.setdefault(key,x)
    return list(distinct.values())


def group(c):
    return c["family"],c["assay"]


def probe_spec(cases, leads):
    """Associate frozen matched cue occurrences with the original Eq. 27."""
    from advisory_trace_run import spans_by_role

    selected=defaultdict(set)
    rows=[]
    for c in cases:
        spans=spans_by_role(c)
        for condition,positive in c["probe"].items():
            # The two risk factors are evaluated at their own physical
            # operands. The two liquidity direction groups use the
            # symmetric nine-day-gap pair, not the additional 31-day holdout.
            if c["assay"]=="direction" and c["id"].endswith("-9"):
                continue
            cue={}
            for n in leads:
                if (n["family"],n["assay"])!=group(c):
                    continue
                r=n["role"]
                if condition=="cedar_higher_return" and "_return_" not in r:
                    continue
                if condition=="cedar_higher_risk" and "_loss_" not in r:
                    continue
                site,i=n["node"][:2]
                name=":".join((*group(c),condition))
                cue[r]=spans[r]["positions"]
                for m in OWNERS:
                    selected[m,site,name,r].add(i)
            if cue:
                rows.append({"id":c["id"],"concept":name,"condition":"P" if positive else "N","anchors":cue})
    return rows,selected


def measure_transfer(exp,c,leads,end):
    from advisory_trace_run import exact_transfer, spans_by_role
    from component_circuit import user_content_positions
    from focused_replay import evaluate
    from trace_experiment1 import output_probe

    ids=c["prefix_ids"]
    g,v=exp.context(ids,user_content_positions(exp.tokens,ids))
    baseline={m:evaluate(model,c["fixed"][0]["pair"],exp.device) for m,model in exp.models.items()}
    spans=spans_by_role(c)
    positions={i for s in spans.values() for i in s["positions"]}
    sites={x["node"][0] for x in leads}
    reads={m:{site:{t:{} for t in sorted(positions)} for site in sorted(sites)} for m in OWNERS}
    interventions=[]
    for n in leads:
        if time.monotonic()>=end:
            raise TimeoutError("The bounded trace reached its working deadline")
        site,i=n["node"][:2]
        k=exp.sites[site]["bank"]
        for t in spans[n["role"]]["positions"]:
            if g[k][t,i]:
                for m in OWNERS:
                    reads[m][site][t][i]=(exp.state(m,(site,i,t),g,v)["e"],None)
        t=exact_transfer(n,c)
        active=t is not None and bool(g[k][t,i])
        interventions.append({"source":n["source"],"role":n["role"],"node":[site,i,t],"active":active,
            "output":output_probe(exp,c["view"],[(site,i,t)],g,c) if active else None})
    return {"case":c["id"],"baseline":baseline,"interventions":interventions,"readings":reads}


def evaluate_probes(rows,readings,selected):
    from discovery_core import probe_scores

    for concept in sorted({x["concept"] for x in rows}):
        sites=sorted({s for _,s,k,_ in selected if k==concept})
        yield from probe_scores([x for x in rows if x["concept"]==concept],readings,sites,selected)


def run(packet_path, approval_path, directory):
    p=authorize(packet_path,approval_path)
    job=os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("Expected an authorized Slurm allocation")
    import torch
    if torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one B200")
    from aspd.multimodel.llama_four.settings import atomic_json
    from audit_task import RUN, SNAPSHOT
    from gpu_task import Experiment
    from operator_scan import counts
    from phase1 import native_parity
    from semantic_eval import unchanged
    from trace_experiment1 import trace

    if p["snapshot"]!=SNAPSHOT:
        raise ValueError("Targeted packet changed the ASPD checkpoint")
    end=time.monotonic()+25*60
    directory.mkdir(mode=0o700)
    (directory/"graphs").mkdir()
    (directory/"transfer").mkdir()
    exp=Experiment(SimpleNamespace())
    match=native_parity(exp)
    if match["status"]!="PASS" or unchanged(exp.models,RUN)!=p["expected_native_hashes"]:
        raise ValueError("Native model parity failed")
    identity={"job":job,"packet_sha256":digest(packet_path),"snapshot":SNAPSHOT}
    atomic_json(directory/"start.json",{**identity,"parity":match})
    pool=read(RUN/"run/milestones/sparse-12208.json")
    firing={b:counts(pool,b).tolist() for b in ("pre","mid")}
    graphs={}
    for c in p["tasks"]:
        if not c["graph"]:
            continue
        path=directory/"graphs"/f'{c["id"]}.json'
        def save(v):
            atomic_json(path,{"case":c["id"],"view":v})
        g=trace(exp,c,c["view"],firing,end,save)
        save(g)
        if g["completion"]!="COMPLETE":
            raise TimeoutError(f"Saved partial graph for {c['id']}")
        graphs[c["id"]]=g
        print(f"Verified paired graph written for {c['id']}",flush=True)
    leads=nominations(p["tasks"],graphs)
    rows,selected=probe_spec(p["tasks"],leads)
    atomic_json(directory/"probe_plan.json",{"nominations":leads,"rows":rows})
    readings={}
    for c in p["tasks"]:
        if time.monotonic()>=end:
            raise TimeoutError("Saved all completed graphs and transfer receipts")
        z=measure_transfer(exp,c,[n for n in leads if (n["family"],n["assay"])==group(c)],end)
        atomic_json(directory/"transfer"/f'{c["id"]}.json',z)
        readings[c["id"]]=z["readings"]
    # Each concept has its own physical sites. Reusing the scorer with the
    # union of all sites would access absent readings from other concepts.
    q=list(evaluate_probes(rows,readings,selected))
    hashes=unchanged(exp.models,RUN)
    if hashes!=p["expected_native_hashes"]:
        raise ValueError("Native weights changed")
    atomic_json(directory/"complete.json",{**identity,"native_hashes":hashes,"graphs":list(graphs),
        "transfer":list(readings),"eq27":q,"probe_plan_sha256":digest(directory/"probe_plan.json")})


def readback(packet_path,directory,job,old_packet,old_archive):
    from advisory_trace_readback import graph_record
    from discovery_core import eq27
    from verify_trace import verify_output

    p,start,end=read(packet_path),read(directory/"start.json"),read(directory/"complete.json")
    if not (start["job"]==end["job"]==str(job) and start["packet_sha256"]==end["packet_sha256"]==digest(packet_path)
            and end["snapshot"]==p["snapshot"] and start["parity"]["status"]=="PASS"
            and end["native_hashes"]==p["expected_native_hashes"]
            and end["graphs"]==[c["id"] for c in p["tasks"] if c["graph"]]
            and end["transfer"]==[c["id"] for c in p["tasks"]]
            and end["probe_plan_sha256"]==digest(directory/"probe_plan.json")):
        raise ValueError("Terminal trace receipt is missing or incompatible")
    graphs,rows,readings={},{},{}
    for c in p["tasks"]:
        i=c["id"]
        row=read(directory/"transfer"/f"{i}.json")
        if row["case"]!=i or set(row["baseline"])!=set(OWNERS):
            raise ValueError("Invalid transfer record")
        for x in row["interventions"]:
            if x["active"]:
                verify_output(x["output"])
            elif x["output"] is not None:
                raise ValueError("Inactive receipt contains a measured intervention")
        rows[i]={k:v for k,v in row.items() if k!="readings"}
        readings[i]={m:{site:{int(t):{int(f):pair for f,pair in values.items()}
                             for t,values in by_token.items()} for site,by_token in by_site.items()}
                     for m,by_site in row["readings"].items()}
        if c["graph"]:
            graphs[i]=graph_record(c,directory/"graphs"/f"{i}.json")
            if graphs[i]["completion"]!="COMPLETE":
                raise ValueError("Incomplete measured graph")
    leads=nominations(p["tasks"],graphs)
    plan,selected=probe_spec(p["tasks"],leads)
    if (read(directory/"probe_plan.json")!={"nominations":leads,"rows":plan}
        or end["eq27"]!=list(evaluate_probes(plan,readings,selected))):
        raise ValueError("Equation 27 does not match the frozen occurrences")
    for q in end["eq27"]:
        recomputed=eq27(*([x[3] for x in q[k]] for k in ("P","N")))
        if not math.isclose(q["score"],recomputed,abs_tol=1e-10,rel_tol=0):
            raise ValueError("Equation 27 probe score changed")
        if any(not active and e!=0. for k in ("P","N") for _,_,active,e in q[k]):
            raise ValueError("Inactive gate has nonzero e")
    return {"job":str(job),"status":"TERMINAL","packet_sha256":digest(packet_path),
            "graphs":graphs,"transfer":rows,"eq27":end["eq27"],
            "historical_matches":eight_family_matches(graphs,read(old_archive),read(old_packet))}


if __name__=="__main__":
    import json
    p=ArgumentParser(description=__doc__)
    q=p.add_subparsers(dest="mode",required=True)
    launch=q.add_parser("run")
    for x in ("packet","approval","out"):
        launch.add_argument(x,type=Path)
    check=q.add_parser("readback")
    for x in ("packet","directory","old_packet","old_archive","out"):
        check.add_argument(x,type=Path)
    check.add_argument("job",type=int)
    a=p.parse_args()
    if a.mode=="run":
        run(a.packet,a.approval,a.out)
    else:
        data=readback(a.packet,a.directory,a.job,a.old_packet,a.old_archive)
        with a.out.open("x",encoding="utf-8") as stream:
            json.dump(data,stream,indent=2)
            stream.write("\n")
