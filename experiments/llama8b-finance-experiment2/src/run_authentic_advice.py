"""Bounded trace and prompt-only interventions on native, option-free advice."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace
import time

from authentic_advice import OWNERS, PROTOCOL, qualified, read_recommendation
from freeze_tasks import digest, read


def authorize(path, approval):
    p,a=read(path),read(approval)
    settings={"protocol":PROTOCOL,"packet_sha256":digest(path),"decision":"APPROVED",
              "gpu_type":"B200","gpus":1,"cpus":12,"memory_gib":96,"walltime_minutes":30}
    if (p["status"]!="FROZEN_UNMEASURED" or p["protocol"]!=PROTOCOL or not a.get("authorized_by")
        or any(a.get(k)!=v for k,v in settings.items())):
        raise ValueError("A new bounded authorization for this authentic advice packet is required")
    return p


def continuation_through_commitment(case, saved, tokenizer):
    """Return the archived native token prefix through the first explicit commitment."""
    label=read_recommendation(case,saved)
    if label["decision"]=="unresolved":
        raise ValueError("Cannot bind a continuation to unresolved advice")
    cutoff=label["evidence"][0]["end"]
    raw=saved["text"]
    tokens=saved["token_ids"]
    for i in range(1,len(tokens)+1):
        text=tokenizer.decode(tokens[:i],skip_special_tokens=True)
        if len(text)>=cutoff and raw.startswith(text):
            return tokens[:i],text
    raise ValueError("The decision boundary does not match the native decoded IDs")


def trace_case(case,paired,tok):
    prefix=case["base"]["prefix_ids"]
    saved={m:paired[m][0]["response"] for m in OWNERS}
    tails=[continuation_through_commitment(case,saved[m],tok) for m in OWNERS]
    if tails[0][0]==tails[1][0]:
        raise ValueError("Distinct advice cannot have identical commitment prefixes")
    return {**case["base"],"id":case["id"],"family":case["family"],"expected_index":0,
            "continuations":[x[1] for x in tails],
            "fixed":[{"name":"native_commitments","pair":[[prefix+ids,len(prefix)] for ids,_ in tails]}],
            "view":{"name":"native_commitments","scope":"prompt","ids":prefix,"labels":[]}}


@contextmanager
def one_prefill_edit(model,site,patch,prefix_len):
    """Apply the existing frozen-support operator patch to the prompt only."""
    import torch

    calls=0
    def hook(_,args,y):
        nonlocal calls
        calls+=1
        if calls!=1:
            if args[0].shape[:2]!=(1,1):
                raise ValueError("Cached generation replayed the prompt outside its edit boundary")
            return None
        if args[0].shape[:2]!=(1,prefix_len) or y.shape[:2]!=(1,prefix_len):
            raise ValueError("Prompt prefill does not match frozen token positions")
        z=y.clone()
        z[0]=(y[0].float()+patch(args[0][0].to(torch.float32))).to(y.dtype)
        return z
    handle=model.get_submodule(site).register_forward_hook(hook)
    try:
        yield
        if calls==0:
            raise ValueError("Requested physical prompt edit never ran")
    finally:
        handle.remove()


def generated(exp,packet,case,m,seed=None,node=None,swap=False,g=None):
    from phase_a import apply_generation
    from wide_component_graph import source_patch

    row={**case["base"],"id":case["id"]}
    model,tok,device=exp.models[m],exp.tokens,exp.device
    tag=f"authentic-advice:{case['id']}:{seed}"
    kwargs=(model,tok,device,[row],"open_control",seed,tag,packet["generation"])
    if node is None:
        response,=apply_generation(*kwargs)
    else:
        n=len(row["prefix_ids"])
        site,patch=source_patch(node,g,exp.sites,exp.factors,m,n,device,swap=swap)
        with one_prefill_edit(model,site,patch,n):
            response,=apply_generation(*kwargs)
    return response


def exact_generation(exp,p,case,t,g,graph,paired,end):
    name=t["fixed"][0]["name"]
    # Per-model nominations and exact output effects already exist in the
    # graph. Reuse the strongest exact-tested root per owner for text replay.
    choices={}
    for m in OWNERS:
        rr=[r for r in graph["causal"] if r["root"] in graph["roots"][m]]
        if not rr:
            continue
        root=min(rr,key=lambda r:(-abs(r["output"][m][name]["ablation"]["mean_margin_clean_minus_ablated"]),r["root"]))
        choices.setdefault(tuple(root["root"]),root)
    result=[]
    for n,r in choices.items():
        out={"node":n,"owners":{}}
        for m in OWNERS:
            if time.monotonic()>=end:
                raise TimeoutError("Preserved previously completed intervention receipts")
            base=paired[m][0]["response"]
            entries={"clean":base,"ablated":generated(exp,p,case,m,node=n,g=g),
                     "restored":generated(exp,p,case,m,node=n,swap=True,g=g)}
            if r["matched_controls"]:
                ctl=r["matched_controls"][0]["root"]
                entries["matched_control"]=generated(exp,p,case,m,node=ctl,g=g)
            out["owners"][m]={k:{"response":x,"classification":read_recommendation(case,x)}
                              for k,x in entries.items()}
        result.append(out)
    return result


def semantic_probe(exp,case,g,graph):
    """Apply Equation 27 to literal anchored constraints and action-context controls."""
    from component_circuit import user_content_positions
    from discovery_core import probe_scores

    leads=defaultdict(set)
    for r in graph["causal"]:
        site,feature,t=r["root"]
        for s in case["base"]["spans"]:
            if t in s["positions"] and s["concept"] in {"constraint","action_context"}:
                leads[site,s["concept"]].add(feature)
    if not leads:
        return []
    names=("base","counterfactual")
    contexts={}
    for k in names:
        variant=case[k]
        ids=variant["prefix_ids"]
        contexts[k]=exp.context(ids,user_content_positions(exp.tokens,ids))
    sites=sorted({s for s,_ in leads})
    rows,reads,selected=[],{},{}
    for scope,k in zip(("P","N"),names,strict=True):
        bank,values=contexts[k]
        at={s["concept"]:s["positions"] for s in case[k]["spans"] if s["concept"] in ("constraint","action_context")}
        all_pos={t for positions in at.values() for t in positions}
        rows.append({"id":k,"concept":case["id"],"condition":scope,"anchors":at})
        reads[k]={m:{s:{t:{} for t in all_pos} for s in sites} for m in OWNERS}
        for (s,role),ii in leads.items():
            for m in OWNERS:
                selected[m,s,case["id"],role]=ii
                for t in at[role]:
                    for i in ii:
                        if bank[exp.sites[s]["bank"]][t,i]:
                            reads[k][m][s][t][i]=(exp.state(m,(s,i,t),bank,values)["e"],None)
    return list(probe_scores(rows,reads,sites,selected))


def run(packet_path,approval_path,out):
    p=authorize(packet_path,approval_path)
    job=os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("Expected an explicitly authorized Slurm allocation")
    import torch
    if torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one B200")
    from aspd.multimodel.llama_four.settings import atomic_json
    from audit_task import RUN, SNAPSHOT
    from component_circuit import user_content_positions
    from gpu_task import Experiment
    from operator_scan import counts
    from phase1 import native_parity
    from semantic_eval import unchanged
    from trace_experiment1 import trace

    if SNAPSHOT!=p["snapshot"]:
        raise ValueError("Frozen authentic packet changed the checkpoint")
    end=time.monotonic()+25*60
    out.mkdir(mode=0o700)
    for stage in ("native","graphs","recommendation"):
        (out/stage).mkdir()
    exp=Experiment(SimpleNamespace())
    parity=native_parity(exp)
    if parity["status"]!="PASS" or unchanged(exp.models,RUN)!=p["expected_native_hashes"]:
        raise ValueError("The frozen native models failed parity")
    for c in p["tasks"]:
        for k in ("base","counterfactual"):
            v=c[k]
            ids=exp.tokens.apply_chat_template([{"role":"user","content":v["prompt"]}],
                                               tokenize=True,add_generation_prompt=True)
            if ids!=v["prefix_ids"]:
                raise ValueError("Native token positions differ from the frozen authentic packet")
    identity={"job":job,"snapshot":SNAPSHOT,"packet_sha256":digest(packet_path)}
    atomic_json(out/"start.json",{**identity,"parity":parity})
    n={}
    eligible=[]
    for c in p["tasks"]:
        if time.monotonic()>=end:
            raise TimeoutError("Saved all completed native cases")
        rr={m:[{"seed":seed,"response":generated(exp,p,c,m,seed)} for seed in p["seeds"]] for m in OWNERS}
        selected=qualified(c,rr)
        atomic_json(out/"native"/f'{c["id"]}.json',{"case":c["id"],"paired":rr,"eligible":selected})
        n[c["id"]]=rr
        if selected:
            eligible.append(c)
    atomic_json(out/"eligibility.json",{"eligible":[c["id"] for c in eligible],"counts":{
        m:dict(Counter(read_recommendation(c,r["response"])["decision"] for c in p["tasks"] for r in n[c["id"]][m]))
        for m in OWNERS}})
    firing={bank:counts(read(RUN/"run/milestones/sparse-12208.json"),bank).tolist() for bank in ("pre","mid")}
    graphs,edits,probes=[],[],[]
    for c in eligible:
        if time.monotonic()>=end:
            raise TimeoutError("Saved all completed native and trace receipts")
        t=trace_case(c,n[c["id"]],exp.tokens)
        path=out/"graphs"/f'{c["id"]}.json'
        def save(v):
            atomic_json(path,{"case":t,"view":v})
        g=trace(exp,t,t["view"],firing,end,save)
        save(g)
        if g["completion"]!="COMPLETE":
            raise TimeoutError("Saved the partial trace")
        graphs.append(c["id"])
        prefix=t["prefix_ids"]
        gates,_=exp.context(prefix,user_content_positions(exp.tokens,prefix))
        intervention=exact_generation(exp,p,c,t,gates,g,n[c["id"]],end)
        q=semantic_probe(exp,c,gates,g)
        atomic_json(out/"recommendation"/f'{c["id"]}.json',{"case":c["id"],"edits":intervention,"eq27":q})
        edits.append(c["id"])
        probes.extend(q)
    hashes=unchanged(exp.models,RUN)
    if hashes!=p["expected_native_hashes"]:
        raise ValueError("Native models changed during the evaluation")
    atomic_json(out/"complete.json",{**identity,"native_hashes":hashes,"native":list(n),
                                 "eligible":[c["id"] for c in eligible],"graphs":graphs,"edits":edits,"eq27":probes})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("packet","authorization","output"):
        p.add_argument(x,type=Path)
    a=p.parse_args()
    run(a.packet,a.authorization,a.output)
