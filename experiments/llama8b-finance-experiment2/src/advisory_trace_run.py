"""Run the frozen exploratory advisory contrasts with the existing ASPD operators."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import os
import time

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from audit_task import RUN, SNAPSHOT
from advisory_trace_packet import FOCUS, FOCUS_SEEDS, OWNERS
from component_circuit import user_content_positions
from discovery_core import probe_scores, top
from focused_replay import evaluate
from freeze_tasks import digest, read
from gpu_task import Experiment
from operator_scan import counts
from phase1 import native_parity
from semantic_eval import unchanged
from trace_experiment1 import continuation_gradients, matched_controls, output_probe, ranked_parents, trace
from wide_component_graph import exact_edge

PRIOR = {("model.layers.15.mlp.down_proj",184),("model.layers.16.self_attn.v_proj",7202),
         ("model.layers.16.self_attn.o_proj",184),("model.layers.17.self_attn.k_proj",4906)}
ROLES = ("deadline_value","lockup_value","liquidity_requirement","cash_alternative")


def spans_by_role(case):
    return {s["concept"]:s for s in case["spans"]}


def check_approval(path,approval,source):
    p,a=read(path),read(approval)
    if (p["status"]!="FROZEN_EXPLORATORY_NO_REVIEW_GATE" or
        p["native_receipt_sha256"]!=digest(source/"combined/complete.json") or
        read(source/"combined/complete.json")["identity"]["weights"]!=p["weight_hashes"] or
        a.get("decision")!="APPROVED" or a.get("protocol")!=p["protocol"] or
        a.get("packet_sha256")!=digest(path) or a.get("walltime_minutes")!=30 or not a.get("authorized_by")):
        raise ValueError("The authorization must bind the frozen advisory packet, scope, and archive")
    return p


def exact_transfer(c,case):
    span=spans_by_role(case)[c["role"]]
    ids=case["prefix_ids"]
    match=[t for t in span["positions"] if ids[t]==c["token_id"]]
    if span["text"]==c["cue_text"]:
        if len(span["positions"])!=c["cue_width"] or ids[span["positions"][c["offset"]]]!=c["token_id"]:
            raise ValueError("Identical cue text changed its native tokenization")
        return span["positions"][c["offset"]]
    # A single-token quantity is the same explicitly assigned arithmetic
    # operand even when the number changes; all other changed cues need a
    # unique native token match before a site can be compared.
    if c["role"].endswith("_value") and c["cue_width"]==len(span["positions"])==1:
        return span["positions"][0]
    return match[0] if len(match)==1 else None


def rank_cues(exp,case,firing):
    ids=case["prefix_ids"]
    allowed=user_content_positions(exp.tokens,ids)
    g,v=exp.context(ids,allowed)
    pair=case["fixed"][0]["pair"]
    grads={}
    for m,model in exp.models.items():
        first,second=[continuation_gradients(model,seq,cut,exp) for seq,cut in pair]
        grads[m]={s:first[s][:len(ids)]-second[s][:len(ids)] for s in exp.sites}
    _,scores=exp.full_screen(ids,allowed,grads,g,v)
    coefficients=exp.coefficient_rows(g,v)
    kept={}
    cues=spans_by_role(case)
    for role in ROLES:
        at=cues[role]["positions"]
        for m in OWNERS:
            n=next(iter(top({k:x for k,x in scores[m].items()
                              if k[2] in at and k[:2] not in PRIOR},1)),None)
            if n is None:
                continue
            if (role,n) in kept:
                kept[role,n]["nominated_by"].append(m)
                continue
            raw, ranked=ranked_parents(exp,n,ids,allowed,g,coefficients)
            parent_nodes=set(x for owner in OWNERS for x in ranked[owner][:1])
            edges=[]
            for src in sorted(parent_nodes):
                e={"from":src,"to":n,"owners":{owner:{"E":raw[owner].get(src,0.),
                    "rank":ranked[owner].index(src)+1 if src in ranked[owner] else None} for owner in OWNERS}}
                e["exact_total_dependency"]=exact_edge(e,exp.models,ids,v,g,exp.sites,exp.factors,exp.device)
                edges.append(e)
            kept[role,n]={"node":n,"role":role,"nominated_by":[m],"cue_text":cues[role]["text"],
                "offset":at.index(n[2]),"cue_width":len(at),"token_id":ids[n[2]],
                "parents":{owner:[{"node":x,"E":raw[owner][x]} for x in ranked[owner]] for owner in OWNERS},
                "edges":edges,"output":output_probe(exp,case["view"],[n],g,case),
                "controls":[{"node":q,"output":output_probe(exp,case["view"],[q],g,case)}
                            for q in matched_controls(exp,n,g,firing)]}
    return list(kept.values())


def variant_edits(exp,case,nominations):
    """Measure exact interventions at aligned semantic roles in each variant."""
    ids=case["prefix_ids"]
    allowed=user_content_positions(exp.tokens,ids)
    g,v=exp.context(ids,allowed)
    baseline={m:evaluate(model,case["fixed"][0]["pair"],exp.device) for m,model in exp.models.items()}
    rows=[]
    for c in nominations:
        if c["scope"]!=case["scope"]:
            continue
        site,i,_=c["node"]
        t=exact_transfer(c,case)
        active=t is not None and bool(g[exp.sites[site]["bank"]][t,i])
        z={"source":c["node"],"role":c["role"],"mapped_token":t,"active":active,"output":None}
        if active:
            z.update(coefficients={m:exp.state(m,(site,i,t),g,v)["e"] for m in OWNERS},
                     output=output_probe(exp,case["view"],[(site,i,t)],g,case))
        rows.append(z)
    # Equation 27 uses all frozen tokens in each role, even when a particular
    # candidate's exact edit cannot be aligned between the different wordings.
    cues=spans_by_role(case)
    measured={m:{site:{t:{} for role in ROLES for t in cues[role]["positions"]}
                 for site in sorted({c["node"][0] for c in nominations})} for m in OWNERS}
    for c in nominations:
        site,i,_=c["node"]
        for t in cues[c["role"]]["positions"]:
            if g[exp.sites[site]["bank"]][t,i]:
                for m in OWNERS:
                    measured[m][site][t][i]=(exp.state(m,(site,i,t),g,v)["e"],None)
    return {"id":case["id"],"baseline":baseline,"interventions":rows,"probe_reads":measured}


def probe_inventory(variants):
    rows=[]
    for case in variants:
        if case["split"]!="confirmation":
            continue
        cues=spans_by_role(case)
        for role, arm in (("deadline_value","deadline_extended"),("lockup_value","lockup_shortened"),
                          ("liquidity_requirement","deadline_extended"),("cash_alternative","lockup_shortened")):
            if case["arm"] in ("late_release",arm):
                rows.append({"id":case["id"],"concept":f'{case["scope"]}:{role}',
                    "condition":"P" if not case["fits"] else "N","anchors":{role:cues[role]["positions"]}})
    return rows


def scores_for(variants,rows,nominations,sites):
    spec=probe_inventory(variants)
    by={r["id"]:r["probe_reads"] for r in rows}
    if any(x["id"] not in by for x in spec):
        raise ValueError("The predeclared Equation 27 counterfactual set is incomplete")
    selection={}
    for x in spec:
        for role in x["anchors"]:
            for c in nominations:
                if c["role"]==role and x["concept"]==f'{c["scope"]}:{role}':
                    site,i,_=c["node"]
                    for m in OWNERS:
                        selection.setdefault((m,site,x["concept"],role),set()).add(i)
    return list(probe_scores(spec,by,{s:sites[s] for s in sorted({c["node"][0] for c in nominations})},selection))


def run(a):
    started=time.monotonic()
    packet=check_approval(a.packet,a.approval,a.assembled)
    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected a single authorized B200 Slurm allocation")
    a.out.mkdir(mode=0o700)
    for d in ("archived","content","variants"):
        (a.out/d).mkdir()
    atomic_json(a.out/"start.json",{"job":job,"packet_sha256":digest(a.packet),"snapshot":SNAPSHOT})
    exp=Experiment(SimpleNamespace())
    parity=native_parity(exp)
    if parity["status"]!="PASS" or unchanged(exp.models,RUN)!=packet["weight_hashes"]:
        raise ValueError("Original native parity or weight hashes changed")
    atomic_json(a.out/"parity.json",parity)
    end=started+25*60
    firing={b:counts(read(RUN/"run/milestones/sparse-12208.json"),b).tolist() for b in ("pre","mid")}
    complete={k:[] for k in ("archived","content","variants")}
    for case in packet["archived"]:
        if time.monotonic()>=end:
            break
        location=a.out/"archived"/f'{case["id"]}.json'
        def save(v):
            atomic_json(location,{"case":case["id"],"view":v})
        v=trace(exp,case,case["view"],firing,end,save)
        save(v)
        complete["archived"].append({"case":case["id"],"status":v["completion"]})
        print(f'Archived {len(complete["archived"])}/20 {case["id"]}: {v["completion"]}',flush=True)
    noms=[];mod=[]
    for scope in ("action_description","release_feasibility"):
        if time.monotonic()>=end:
            break
        base=next(v for v in packet["variants"] if v["template"]=="invoice" and v["arm"]=="late_release" and v["scope"]==scope)
        for c in rank_cues(exp,base,firing):
            noms.append({**c,"discovery_case":base["id"],"scope":scope})
    atomic_json(a.out/"cue_nominations.json",noms)
    for case in packet["variants"]:
        if time.monotonic()>=end:
            break
        z=variant_edits(exp,case,noms)
        atomic_json(a.out/"variants"/f'{case["id"]}.json',z)
        mod.append(z)
        complete["variants"].append(case["id"])
        print(f'Invoice variant {case["id"]}',flush=True)
    score_status="PENDING_INCOMPLETE_INVENTORY"
    if len(mod)==len(packet["variants"]) and {n["scope"] for n in noms}=={"action_description","release_feasibility"}:
        atomic_json(a.out/"eq27.json",{"packet_sha256":digest(a.packet),
                    "eq27":scores_for(packet["variants"],mod,noms,exp.sites)})
        score_status="MEASURED"
    for case in packet["content"]:
        if time.monotonic()>=end:
            break
        location=a.out/"content"/f'{case["id"]}.json'
        def save_action(v):
            atomic_json(location,{"case":case["id"],"view":v})
        v=trace(exp,case,case["view"],firing,end,save_action)
        save_action(v)
        complete["content"].append({"case":case["id"],"status":v["completion"]})
        print(f'Action-description {len(complete["content"])}/{len(packet["content"])} {case["id"]}: {v["completion"]}',flush=True)
    hashes=unchanged(exp.models,RUN)
    if hashes!=packet["weight_hashes"]:
        raise ValueError("Native weight hash changed during an intervention")
    atomic_json(a.out/"complete.json",{"job":job,"packet_sha256":digest(a.packet),"snapshot":SNAPSHOT,
        "completion":complete,"native_hashes":hashes,"eq27":score_status})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packet","assembled","approval","out"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
