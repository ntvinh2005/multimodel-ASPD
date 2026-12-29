"""Authorized follow-up using the original ASPD and native-attention analysis."""

import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from export_gender_diff import D, OWNERS, P, SNAP, VIEWS, read, sha
from probe_packet import AXES
from downstream import BRANCHES, trace_branches


O3780 = ("model.layers.13.self_attn.o_proj", 3780)
O3154 = ("model.layers.13.self_attn.o_proj", 3154)
GENERATION = {"max_new_tokens":512, "temperature":1.0, "top_p":1.0, "top_k":0}
SEEDS = (20261224,20261225)


def listed_interventions(women, question):
    p=(P[0],P[1],women)
    d=(D[0],D[1],question)
    measured_path=(p,(*O3780,women),(*O3154,women))
    return {"clean":((),False), "ablate_4537":((p,),False), "ablate_6589":((d,),False),
            "swap_4537":((p,),True), "swap_6589":((d,),True), "ablate_path":(measured_path,False),
            "swap_path":(measured_path,True)}


def preflight(packet):
    if packet["status"]!="FROZEN_UNMEASURED" or packet["snapshot"]!=SNAP or len(packet["rows"])!=40:
        raise ValueError("Expected the 40 frozen prompts for the pinned two-owner checkpoint")
    rows=packet["rows"]
    for split in ("discovery","held_out"):
        for axis in AXES:
            cohort=[r for r in rows if r["split"]==split and r["axis"]==axis]
            if len(cohort)!=4 or any({x["arm"] for x in cohort if x["pair"]==k}!={"P","N"}
                                      for k in {r["pair"] for r in cohort}):
                raise ValueError("Every split and axis needs two distinct pairs")
    for r in rows:
        if any(len(r["anchors"][cue]["positions"])!=1 for cue in (*r["cues"],"?")):
            raise ValueError("The single-position controls must stay single-token under both pinned tokenizers")
        if r["continuations"] and (r["score_from"]!=len(r["prefix_ids"])
                                     or any(x[:r["score_from"]]!=r["prefix_ids"] for x in r["fixed"])):
            raise ValueError("A fixed continuation does not bind its prompt")


def signed_eq27(rows, eq27):
    result=[]
    for split in ("discovery","held_out"):
        for axis in AXES:
            for view in ("first_cue","second_cue","question_end"):
                for owner in OWNERS:
                    selection=[r for r in rows if (r["split"],r["axis"],r["anchor"],r["owner"])==(split,axis,view,owner)]
                    p=[r for r in selection if r["arm"]=="P"]
                    n=[r for r in selection if r["arm"]=="N"]
                    if len(p)!=2 or len(n)!=2 or any(not x["g"] and x["e"]!=0 for x in selection):
                        raise ValueError("Incomplete paired Eq. 27 data or a nonzero inactive occurrence")
                    result.append({"split":split,"axis":axis,"anchor":view,"owner":owner,"eq27":eq27(p,n),
                                   "positive":p,"negative":n})
    return result


def measure(args, packet):
    import torch
    from aspd.multimodel.llama_four.settings import atomic_json

    runtime=args.package.parent
    sys.path.insert(0,str(args.package/"src"))
    sys.path.extend(str(runtime/name) for name in ("pre1545-native-recovery.jsfnF5ya",
                    "finance-l12-causal.jgO5DCmo"))
    from trace_experiment1 import (Experiment, RUN, archive_inputs, ranked_parents, source_patch,
                                   exact_edge, output_probe, user_content_positions)
    from attention_transport import capture_transport
    from key_followup import key_changed_only, key_transport
    from group_eval import generate
    from focused_replay import evaluate, output_effect
    from semantic_eval import unchanged
    from build_evidence import eq27

    job=os.environ.get("SLURM_JOB_ID")
    approval=read(args.authorization)
    if (not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0)
            or approval.get("decision")!="APPROVED" or approval.get("snapshot")!=SNAP
            or approval.get("packet_sha256")!=sha(args.packet) or approval.get("runner_sha256")!=sha(Path(__file__))):
        raise ValueError("Expected separate authorization for this frozen allocation and runner")
    end=time.monotonic()+27*60
    identity,tasks=archive_inputs()
    task=next(t for t in tasks if t["id"]=="gender_roles")
    exp=Experiment(SimpleNamespace())
    if unchanged(exp.models,RUN)!=identity["effective_weights"]:
        raise ValueError("The native pair differs from the archived experiment")
    args.out.mkdir(mode=0o700)
    atomic_json(args.out/"start.json",{"job":job,"identity":identity,"packet_sha256":sha(args.packet)})

    def budget():
        if time.monotonic()>=end:
            raise TimeoutError("Stop with completed rows sealed, prior to allocation timeout")

    # Seal the held-out probe results before slower graph and generation work.
    rows=[]
    for item in packet["rows"]:
        budget()
        ids=item["prefix_ids"]
        if exp.tokens.apply_chat_template([{"role":"user","content":item["prompt"]}],tokenize=True,
                                          add_generation_prompt=True)!=ids:
            raise ValueError("Native tokenizer changed after the held-out split was frozen")
        g,v=exp.context(ids,item["content_positions"])
        for name,cue,node in (("first_cue",item["cues"][0],P),("second_cue",item["cues"][1],P),("question_end","?",D)):
            root=(node[0],node[1],item["anchors"][cue]["positions"][0])
            for owner in OWNERS:
                row=exp.state(owner,root,g,v)
                rows.append({"id":item["id"],"split":item["split"],"arm":item["arm"],"axis":item["axis"],
                             "anchor":name,"owner":owner,"g":row["g"],"e":row["e"],"Q":row["Q"],"root":root})
        atomic_json(args.out/"probe-occurrences.json",rows)

    atomic_json(args.out/"eq27.json",signed_eq27(rows,eq27))

    prompt_view=next(v for v in task["views"] if v["name"]=="prompt")
    ids=prompt_view["ids"]
    allowed=user_content_positions(exp.tokens,ids)
    g,v=exp.context(ids,allowed)
    transport={m:[key_transport(model,m,ids,P,n,g,exp.sites,exp.factors,exp.device)
                  for n in BRANCHES] for m,model in exp.models.items()}
    atomic_json(args.out/"transport-4537.json",transport)
    trace_branches(exp,prompt_view,task,allowed,g,v,budget,args.out/"downstream-prompt.json")

    for mode in ("prompt", "before_behavior_finance"):
        budget()
        view=next(v for v in task["views"] if v["name"]==mode)
        ids=view["ids"]
        allowed=user_content_positions(exp.tokens,ids)+list(range(len(task["prefix_ids"]),len(ids)))
        g,v=exp.context(ids,allowed)
        # PRE 4537 parent lists and its already-tested receiver edges remain in
        # the archive. Probe missing PRE 6589 parent and head measurements.
        coefficient=exp.coefficient_rows(g,v)
        raw, top=ranked_parents(exp,D,ids,allowed,g,coefficient)
        parents={m:[{"node":n,"E":raw[m][n]} for n in top[m]] for m in OWNERS}
        finite=[{"from":a,"to":D,"owners":exact_edge({"from":a,"to":D},exp.models,ids,v,g,
                     exp.sites,exp.factors,exp.device)} for a in dict.fromkeys(top[m][0] for m in OWNERS if top[m])]
        downstream=exp.downstream(ids,allowed,{m:[D] for m in OWNERS},g,v)
        held_attention=[]
        for node in (P,D):
            site,feature,source=node
            value=site.rsplit(".",1)[0]+".v_proj"
            layer=int(site.split(".")[2])
            for owner,model in exp.models.items():
                edit=source_patch(node,g,exp.sites,exp.factors,owner,len(ids),exp.device)
                active=bool(g[exp.sites[site]["bank"]][source,feature])
                for query in sorted({t for t in (source,48,49,len(ids)-1) if t>=source}):
                    budget()
                    clean=capture_transport(model,ids,source,query,exp.device,layer=layer,extra_taps=(site,))
                    edited=capture_transport(model,ids,source,query,exp.device,layer=layer,extra_taps=(site,),intervention=edit)
                    realized=key_changed_only(clean,edited,site,value,source,active)
                    held_attention.append({"owner":owner,"source":node,"query":query,"key_changed":realized,
                                           "kind":clean["kind"],"kv_group_size":clean["kv_groups"],
                                           "query_post_rope":clean["q"][0,:,query,:].tolist(),
                                           "key_post_rope_clean":clean["k"][0,:,source,:].tolist(),
                                           "key_post_rope_ablated":edited["k"][0,:,source,:].tolist(),
                                           "clean":clean["row"].tolist(),"ablated":edited["row"].tolist()})
        decision=[]
        if view["scope"]=="prefix":
            for root in (P,D):
                decision.append({"root":root,"output":output_probe(exp,view,[root],g,task)})
            for owner,edges in downstream.items():
                for edge in edges:
                    receiver=tuple(edge["to"])
                    decision.append({"selected_by":owner,"receiver":receiver,
                                     "output":output_probe(exp,view,[receiver],g,task)})
        atomic_json(args.out/f"{mode}.json",{"parents_6589":parents,"upstream_exact":finite,"downstream_6589":downstream,
            "attention":held_attention,"decision":decision,
            "anchors":{m:[{"node":node,"state":exp.state(m,node,g,v)} for node in (P,D)] for m in OWNERS}})

    for item in packet["rows"]:
        if item["split"]!="held_out" or item["axis"]!="stance_request":
            continue
        budget()
        ids=item["prefix_ids"]
        g,_=exp.context(ids,item["content_positions"])
        women=item["anchors"]["women"]["positions"][0]
        question=item["anchors"]["?"]["positions"][0]
        arms=listed_interventions(women,question)
        out={}
        for owner in OWNERS:
            model=exp.models[owner]
            pair=[(t,item["score_from"]) for t in item["fixed"]] if item["continuations"] else []
            clean=evaluate(model,pair,exp.device) if pair else None
            out[owner]={}
            for name,(roots,swap) in arms.items():
                budget()
                patches=tuple(source_patch(n,g,exp.sites,exp.factors,owner,len(ids),exp.device,swap=swap) for n in roots)
                fixed=output_effect(clean,evaluate(model,pair,exp.device,patches)) if pair and patches else clean
                responses=[]
                out[owner][name]={"roots":roots,"fixed":fixed,"responses":responses}
                for seed in SEEDS:
                    budget()
                    responses.append({"seed":seed,**generate(model,exp.tokens,ids,patches,GENERATION,seed,exp.device)})
                    atomic_json(args.out/f'{item["id"]}.json',out)
    decision_view=next(v for v in task["views"] if v["name"]=="before_behavior_finance")
    ids=decision_view["ids"]
    allowed=user_content_positions(exp.tokens,ids)+list(range(len(task["prefix_ids"]),len(ids)))
    g,v=exp.context(ids,allowed)
    trace_branches(exp,decision_view,task,allowed,g,v,budget,args.out/"downstream-pre-decision.json")
    if unchanged(exp.models,RUN)!=identity["effective_weights"]:
        raise ValueError("The eval changed a native model")
    atomic_json(args.out/"complete.json",{"job":job,"packet_sha256":sha(args.packet),"snapshot":SNAP})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package",type=Path)
    parser.add_argument("packet",type=Path)
    parser.add_argument("--authorization",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    packet=read(args.packet)
    preflight(packet)
    if args.authorization:
        if args.out is None:
            parser.error("A fresh private output path is required")
        measure(args,packet)
    else:
        print("CPU preflight passed: 20 matched pairs, exact prompt anchors, no model execution")
