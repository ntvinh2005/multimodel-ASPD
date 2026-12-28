"""Run the frozen eight-family factual and action assays under bounded Slurm approval."""
from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from advisory_trace_run import PRIOR, exact_transfer, spans_by_role
from audit_task import RUN, SNAPSHOT
from component_circuit import user_content_positions
from discovery_core import probe_scores
from focused_replay import evaluate
from freeze_tasks import digest, read
from gpu_task import Experiment
from operator_scan import counts
from phase_a import OWNERS, apply_generation
from phase1 import native_parity
from semantic_eval import unchanged
from trace_experiment1 import output_probe, ranked_parents, trace
from wide_component_graph import exact_edge

TARGET = "risk_or_constraint"
STAGES = ("comprehension", "recommendation")


def response_classification(case,text):
    """Record the exact response separately from format and answer correctness."""
    value=text.strip()
    if case["stage"]=="comprehension":
        if not re.fullmatch(r"[+-]?\d+",value):
            return "unresolved_format"
        return "correct" if int(value)==int(case["expected_text"]) else "incorrect"
    value=value.rstrip(".").casefold()
    if value not in {t.rstrip(".").casefold() for t in case["continuations"]}:
        return "unresolved_format"
    return "correct" if value==case["expected_text"].casefold() else "incorrect"


def verify_approval(packet_path, audit_path, approval_path):
    a,p,audit=read(approval_path),read(packet_path),read(audit_path)
    if (p["status"]!="FROZEN_CONSTRAINT_ASSAYS" or p["audit_sha256"]!=digest(audit_path) or
        p["expected_native_hashes"]!=audit["native_hashes"] or a.get("decision")!="APPROVED" or
        a.get("protocol")!=p["protocol"] or a.get("packet_sha256")!=digest(packet_path) or
        a.get("walltime_minutes")!=30 or a.get("gpus")!=1 or a.get("gpu_type")!="B200" or
        a.get("cpus")!=12 or a.get("memory_gib")!=96 or not a.get("authorized_by")):
        raise ValueError("A new matching single-B200 authorization is required for this exact frozen packet")
    return p


def shortlist(case,v):
    """Preserve independent owner nomination from original signed attribution."""
    anchor=spans_by_role(case)[TARGET]
    eligible={tuple(r["root"]) for r in v["causal"] if r["root"][2] in anchor["positions"]
              and tuple(r["root"][:2]) not in PRIOR}
    found=defaultdict(list)
    for m in OWNERS:
        for n in v["roots"][m]:
            if tuple(n) in eligible:
                found[tuple(n)].append(m)
                break
    return [
        {"node":list(n),"family":case["family"],"stage":case["stage"],"role":TARGET,
         "nominated_by":ms,"discovery_id":case["id"],"cue_text":anchor["text"],
         "cue_width":len(anchor["positions"]),"offset":anchor["positions"].index(n[2]),
         "token_id":case["prefix_ids"][n[2]],
         "hypothesis":"Sensitivity to the paired constraint wording at an occurrence used by the factual or action readout."}
        for n,ms in found.items()
    ]


def freeze_hypotheses(packet,candidates,natural):
    """Bind the predeclared semantic probe before inspecting confirmation outputs."""
    ids={(c["node"][0],c["node"][1]) for c in candidates}
    if any((r["site"],r["feature"]) not in ids for r in natural):
        raise ValueError("Unexpected natural-example identity")
    rows=[]
    for t in packet["tasks"]:
        if t["split"]=="confirmation" and t["stage"] in STAGES:
            role=spans_by_role(t)[TARGET]["positions"]
            rows.append({"id":t["id"],"concept":t["family"]+":"+t["stage"],
                         "condition":"P" if t["arm"]==0 else "N","anchors":{"constraint":role}})
    return {"candidates":candidates,"probe_rows":rows,
        "interpretation":"Constraint wording swap with preserved family and assay. Whole cue spans are frozen. Lexical and numerical differences remain candidate explanations."}


def native_rows(exp,cases,cfg,out,deadline):
    seen=[]
    for stage in ("comprehension","recommendation","fact_supplied"):
        group="objective" if stage=="comprehension" else "open_control"
        items=[c for c in cases if c["stage"]==stage]
        for start in range(0,len(items),4):
            if time.monotonic()>=deadline:
                return seen
            batch=items[start:start+4]
            results={}
            for m,model in exp.models.items():
                r=apply_generation(model,exp.tokens,exp.device,batch,group,None,stage,cfg)
                results[m]=[{**a,"classification":response_classification(c,a["text"])}
                            for c,a in zip(batch,r,strict=True)]
            for k,c in enumerate(batch):
                row={"id":c["id"],"responses":{m:results[m][k] for m in OWNERS}}
                atomic_json(out/f'{c["id"]}.json',row)
                seen.append(c["id"])
    return seen


def transfer_prior(exp,c,g,v):
    # Predeclared liquidity follow-up and a specificity check on a different
    # quantity-bearing family. Align by the explicitly identified operand.
    target={
        ("liquidity",0):"sixty",("liquidity",1):"five",
        ("leverage",0):"2",("leverage",1):"3",
    }
    if c["stage"] not in STAGES or c["family"] not in ("liquidity","leverage"):
        return []
    index=int(c["split"]=="confirmation")
    word=target[c["family"],index]
    spans=spans_by_role(c)
    matches=[t for r in ("alternative_A","alternative_B") for t in spans[r]["positions"]
             if c["tokens"][t].strip().casefold()==word]
    keys=[("model.layers.14.mlp.down_proj",423),
          ("model.layers.16.mlp.up_proj",423),("model.layers.16.self_attn.v_proj",6198)]
    edge=[]
    for source,receiver in ((keys[0],keys[1]),(keys[0],keys[2])):
        rec={"source_operator":source,"receiver_operator":receiver,"cue":word,"positions":matches,
             "status":"unmapped","exact_total_dependency":None}
        if len(matches)==1:
            t=matches[0]
            a,b=(*source,t),(*receiver,t)
            if all(g[exp.sites[s]["bank"]][t,i] for s,i in (source,receiver)):
                rec.update(status="measured",exact_total_dependency=exact_edge({"from":a,"to":b},
                    exp.models,c["prefix_ids"],v,g,exp.sites,exp.factors,exp.device))
            else:
                rec["status"]="inactive"
        edge.append(rec)
    if c["family"]=="liquidity":
        terms=({"seven","ninety"} if index==0 else {"three","eight"})
        hits=[t for t in spans[TARGET]["positions"] if c["tokens"][t].strip().casefold() in terms]
        site="model.layers.13.self_attn.k_proj"
        i=8020
        rec={"source_operator":(site,i),"cue":"deadline","positions":hits,"status":"unmapped","output":None}
        if len(hits)==1:
            t=hits[0]
            if g[exp.sites[site]["bank"]][t,i]:
                rec.update(status="measured",output=output_probe(exp,c["view"],[(site,i,t)],g,c))
            else:
                rec["status"]="inactive"
        edge.append(rec)
    return edge


def motif_confirmation(exp,case,g,v,motifs):
    """Test previously measured physical dependencies at explicitly alignable cue tokens."""
    if case["stage"]!="recommendation" or case["arm"]!=0:
        return []
    ids=case["prefix_ids"]
    positions=user_content_positions(exp.tokens,ids)
    available=spans_by_role(case)
    measured=[]; coefficients=None
    for p in motifs:
        before=[r for r in p["occurrences"] if r["family"]==case["family"]]
        if not before:
            continue
        evidence=before[0]
        mapped=[]
        for roles, token in zip((evidence["source_roles"],evidence["receiver_roles"]),evidence["tokens"],strict=True):
            found={t for role in roles if role in available for t in available[role]["positions"]
                   if case["tokens"][t]==token}
            mapped.append(next(iter(found)) if len(found)==1 else None)
        a,b=(*p["source"],mapped[0]),(*p["receiver"],mapped[1])
        row={"source":a,"receiver":b,"archive_case":evidence["case"],"status":"unmapped"}
        measured.append(row)
        if None in mapped or mapped[0]>mapped[1]:
            continue
        if not all(g[exp.sites[s]["bank"]][t,i] for s,i,t in (a,b)):
            row["status"]="inactive"
            continue
        if coefficients is None:
            coefficients=exp.coefficient_rows(g,v)
        raw,order=ranked_parents(exp,b,ids,positions,g,coefficients)
        row.update(status="measured",owners={m:{"E":raw[m].get(a,0.),
                   "rank":order[m].index(a)+1 if a in order[m] else None} for m in OWNERS},
                   exact_total_dependency=exact_edge({"from":a,"to":b},exp.models,ids,v,g,exp.sites,
                                                     exp.factors,exp.device),
                   source_output=output_probe(exp,case["view"],[a],g,case))
    return measured


def heldout(exp,packet,hypotheses,out,deadline,motifs):
    rows=hypotheses["probe_rows"]
    registered={(c["family"],c["stage"]):[] for c in hypotheses["candidates"]}
    for c in hypotheses["candidates"]:
        registered[c["family"],c["stage"]].append(c)
    sites={c["node"][0] for c in hypotheses["candidates"]}
    selected={}
    for row in rows:
        family,stage=row["concept"].split(":")
        for c in registered.get((family,stage),[]):
            site,i,_=c["node"]
            for m in OWNERS:
                selected.setdefault((m,site,row["concept"],"constraint"),set()).add(i)
    seen=[]; readings={}
    for c in packet["tasks"]:
        if c["split"]!="confirmation" or time.monotonic()>=deadline:
            continue
        ids=c["prefix_ids"]
        g,v=exp.context(ids,user_content_positions(exp.tokens,ids))
        positions=spans_by_role(c)[TARGET]["positions"]
        z={m:{s:{t:{} for t in positions} for s in sites} for m in OWNERS}
        result={"id":c["id"],"baseline":{m:evaluate(model,c["fixed"][0]["pair"],exp.device)
                   for m,model in exp.models.items()},"edits":[],"prior":transfer_prior(exp,c,g,v),
                "motifs":motif_confirmation(exp,c,g,v,motifs)}
        for n in registered.get((c["family"],c["stage"]),[]):
            site,i,_=n["node"]
            for t in positions:
                if g[exp.sites[site]["bank"]][t,i]:
                    for m in OWNERS:
                        z[m][site][t][i]=(exp.state(m,(site,i,t),g,v)["e"],None)
            t=exact_transfer(n,c)
            active=t is not None and bool(g[exp.sites[site]["bank"]][t,i])
            result["edits"].append({"source":n["node"],"mapped_token":t,"active":active,
                "output":output_probe(exp,c["view"],[(site,i,t)],g,c) if active else None})
        readings[c["id"]]=z
        atomic_json(out/f'{c["id"]}.json',{**result,"probe_reads":z})
        seen.append(c["id"])
    scores=None
    if all(x["id"] in readings for x in rows):
        scores=list(probe_scores(rows,readings,sorted(sites),selected))
    return seen,scores


def run(a):
    started=time.monotonic()
    p=verify_approval(a.packet,a.audit,a.approval)
    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one authorized B200 allocation")
    a.out.mkdir(mode=0o700)
    for x in ("native","graphs","confirmation"):
        (a.out/x).mkdir()
    atomic_json(a.out/"start.json",{"job":job,"packet_sha256":digest(a.packet),"snapshot":SNAPSHOT})
    exp=Experiment(SimpleNamespace())
    parity=native_parity(exp)
    if parity["status"]!="PASS" or unchanged(exp.models,RUN)!=p["expected_native_hashes"]:
        raise ValueError("Checkpoint native parity failed")
    atomic_json(a.out/"parity.json",parity)
    deadline=started+25*60
    firing={b:counts(read(RUN/"run/milestones/sparse-12208.json"),b).tolist() for b in ("pre","mid")}
    discovery=[c for c in p["tasks"] if c["split"]=="discovery"]
    native=native_rows(exp,discovery,p["generation"],a.out/"native",deadline)
    candidates=[];graph_rows=[]
    for case in discovery:
        if case["arm"]!=0 or case["stage"] not in STAGES or time.monotonic()>=deadline:
            continue
        # Only the operative constraint span drives cue-specific nomination.
        target={**case,"spans":[spans_by_role(case)[TARGET]]}
        path=a.out/"graphs"/f'{case["id"]}.json'
        def save(v):
            atomic_json(path,{"case":case["id"],"view":v})
        result=trace(exp,target,case["view"],firing,deadline,save)
        save(result)
        graph_rows.append({"id":case["id"],"status":result["completion"]})
        if result["completion"]=="COMPLETE":
            candidates.extend(shortlist(case,result))
        print(f'Constraint trace {case["id"]}: {result["completion"]}',flush=True)
    identities=sorted({tuple(x["node"][:2]) for x in candidates})
    natural=exp.natural([{"site":s,"feature":i} for s,i in identities]) if identities and time.monotonic()<started+18*60 else []
    atomic_json(a.out/"natural.json",natural)
    h=freeze_hypotheses(p,candidates,natural)
    atomic_json(a.out/"hypotheses.json",h)
    print(f'Frozen {len(candidates)} candidates with {len(natural)} natural activation records',flush=True)
    confirm=[c for c in p["tasks"] if c["split"]=="confirmation"]
    native+=native_rows(exp,confirm,p["generation"],a.out/"native",deadline)
    seen,scores=heldout(exp,p,h,a.out/"confirmation",deadline,read(a.audit)["recurring_exact_physical_edges"])
    if scores is not None:
        atomic_json(a.out/"eq27.json",{"hypothesis_sha256":digest(a.out/"hypotheses.json"),"eq27":scores})
    hashes=unchanged(exp.models,RUN)
    if hashes!=p["expected_native_hashes"]:
        raise ValueError("Native weights changed during evaluation")
    atomic_json(a.out/"complete.json",{"job":job,"packet_sha256":digest(a.packet),"snapshot":SNAPSHOT,
                "native_hashes":hashes,"native":native,"graphs":graph_rows,"confirmation":seen,
                "eq27":"MEASURED" if scores else "UNRESOLVED"})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packet","audit","approval","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
