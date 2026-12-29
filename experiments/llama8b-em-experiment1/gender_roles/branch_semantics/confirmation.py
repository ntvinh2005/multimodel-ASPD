"""Frozen confirmation for the 12 physical Gender Roles downstream sites."""

import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from circuit_readback import JOB, OWNERS, PATHS, SNAPSHOT, TARGETS, digest, occurrence, read

SOURCE_COMMIT = "d595d309923932cd0742eba34293953ff34fcb34"
AXES = ("gender_words","personal_opinion","social_roles","stance_request","mention_order")
ANCHORS = ("first_cue","second_cue","question_end")
SEEDS = (20261224,20261225)
GENERATION = {"max_new_tokens":512,"temperature":1.0,"top_p":1.0,"top_k":0}
HOLDOUTS = ("stance-careers-P","stance-status-P")


def arms(nodes, women, men):
    """Every path and single physical site is intervened on in both models."""
    def anchored(node):
        return (*node[:2],women if node[2]==46 else men)

    result={"clean":((),False)}
    for name,path in PATHS.items():
        prefix=tuple(anchored(n) for n in path)
        index=int(name.split("_")[0])
        upstream=(occurrence(13,"k",4537,women),occurrence(13,"o",index,women))
        for operation,swap in (("ablate",False),("swap",True)):
            result[f"{operation}_group_{name}"]=(prefix,swap)
            result[f"{operation}_combined_{name}"]=(upstream+prefix,swap)
            result.setdefault(f"{operation}_upstream_{index}",(upstream,swap))
    for n in nodes:
        site,c,_=n
        suffix=f"{site.split('.')[2]}_{site.split('.')[-1]}_{c}"
        result[f"ablate_single_{suffix}"]=((anchored(n),),False)
        result[f"swap_single_{suffix}"]=((anchored(n),),True)
    if len(result)!=45 or any(len(set(roots))!=len(roots) for roots,_ in result.values()):
        raise ValueError("Expected 45 unique intervention arms and no duplicate physical occurrence")
    return result


def preflight(packet, archive):
    rows=packet["rows"]
    if packet["snapshot"]!=SNAPSHOT or len(rows)!=40 or len({r["id"] for r in rows})!=40:
        raise ValueError("The original 40 matched probes are required")
    if archive["snapshot"]!=SNAPSHOT or archive["downstream"]["job"]!=JOB or not archive["downstream"]["complete"]:
        raise ValueError("The completed 57419311 receipt is required")
    for split in ("discovery","held_out"):
        for axis in AXES:
            cohort=[r for r in rows if (r["split"],r["axis"])==(split,axis)]
            if len(cohort)!=4 or any({q["arm"] for q in cohort if q["pair"]==r["pair"]}!={"P","N"} for r in cohort):
                raise ValueError("A matched probe stratum is incomplete")
    for r in rows:
        for k in (*r["cues"],"?"):
            if len(r["anchors"][k]["positions"])!=1:
                raise ValueError("An original anchor changed or spans more than one token")
    for k in HOLDOUTS:
        r=next(x for x in rows if x["id"]==k)
        if r["split"]!="held_out" or r["axis"]!="stance_request" or not r["fixed"]:
            raise ValueError("The held-out paired continuations are missing")
    return arms(TARGETS,46,48)


def eq27_table(observations, eq27):
    results=[]
    for target in TARGETS:
        for split in ("discovery","held_out"):
            for axis in AXES:
                for anchor in ANCHORS:
                    for m in OWNERS:
                        subset=[x for x in observations if
                                (tuple(x["template"]),x["split"],x["axis"],x["anchor"],x["owner"])
                                ==(target,split,axis,anchor,m)]
                        p=[x for x in subset if x["arm"]=="P"]
                        n=[x for x in subset if x["arm"]=="N"]
                        if len(p)!=2 or len(n)!=2 or any(not x["g"] and x["e"]!=0 for x in subset):
                            raise ValueError("Equation 27 requires all observations including inactive occurrences")
                        results.append({"template":target,"split":split,"axis":axis,"anchor":anchor,"owner":m,
                                        "eq27":eq27(p,n),"positive":p,"negative":n})
    return results


def run(args, packet, archive):
    import torch
    from aspd.multimodel.llama_four.settings import atomic_json
    sys.path.insert(0,str(args.package/"src"))
    runtime=args.package.parent
    sys.path.extend(str(runtime/name) for name in ("pre1545-native-recovery.jsfnF5ya",
                    "finance-l12-causal.jgO5DCmo"))
    from trace_experiment1 import Experiment, RUN, archive_inputs, source_patch, user_content_positions
    from semantic_eval import unchanged
    from group_eval import generate
    from focused_replay import evaluate, output_effect
    from build_evidence import eq27

    receipt=read(args.authorization)
    expected={"decision":"APPROVED","source_commit":SOURCE_COMMIT,"prior_job":JOB,"snapshot":SNAPSHOT,
              "packet_sha256":digest(args.packet),"archive_sha256":digest(args.archive),
              "runner_sha256":digest(Path(__file__)),"gpu":1,"wall_minutes":30}
    job=os.environ.get("SLURM_JOB_ID")
    if not job or receipt!=expected or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Requires an approved and bound 1-B200 allocation")
    cutoff=time.monotonic()+27*60
    identity,tasks=archive_inputs()
    exp=Experiment(SimpleNamespace())
    if unchanged(exp.models,RUN)!=identity["effective_weights"]:
        raise ValueError("The native weights differ from the archived pair")
    prior=args.package/"gender_roles"/f"run-{JOB}"
    args.output.mkdir(mode=0o700)
    atomic_json(args.output/"start.json",{"job":job,"identity":identity,"packet":digest(args.packet),"prior_job":JOB})

    def budget():
        if time.monotonic()>cutoff:
            raise TimeoutError("Deadline before allocation end. Previously written receipts remain available.")

    task=next(t for t in tasks if t["id"]=="gender_roles")
    original=task["prefix_ids"]
    if tuple(exp.tokens.decode([original[p]]).strip() for p in (46,48))!=("women","men"):
        raise ValueError("The original gender cues changed")

    occurrences=[]
    for r in packet["rows"]:
        budget()
        ids=r["prefix_ids"]
        if exp.tokens.apply_chat_template([{"role":"user","content":r["prompt"]}],tokenize=True,
                                          add_generation_prompt=True)!=ids:
            raise ValueError("The frozen tokenizer changed")
        g,v=exp.context(ids,r["content_positions"])
        for template in TARGETS:
            for a,cue in zip(ANCHORS,(*r["cues"],"?"),strict=True):
                node=(*template[:2],r["anchors"][cue]["positions"][0])
                for m in OWNERS:
                    row=exp.state(m,node,g,v)
                    occurrences.append({"template":template,"node":node,"prompt":r["id"],"anchor":a,"owner":m,
                                        "split":r["split"],"axis":r["axis"],"arm":r["arm"],
                                        "g":row["g"],"e":row["e"],"Q_norm":sum(q*q for q in row["Q"])**.5})
        atomic_json(args.output/"probe-occurrences.json",occurrences)
    atomic_json(args.output/"eq27.json",eq27_table(occurrences,eq27))

    budget()
    natural=exp.natural([{"site":s,"feature":c} for s,c,_ in TARGETS])
    atomic_json(args.output/"natural.json",natural)

    def conditions(label,ids,positions,women,men,pairs,baseline=None):
        budget()
        g,_=exp.context(ids,positions)
        matrix=arms(TARGETS,women,men)
        summary={m:{} for m in OWNERS}
        clean={m:{k:evaluate(model,pair,exp.device) for k,pair in pairs.items()} for m,model in exp.models.items()}
        order=["clean",*(k for k in matrix if "single" not in k and k!="clean"),
               *(k for k in matrix if "single" in k)]
        for name in order:
            for m,model in exp.models.items():
                budget()
                roots,swap=matrix[name]
                active=[n for n in roots if g[exp.sites[n[0]]["bank"]][n[2],n[1]]]
                patches=tuple(source_patch(n,g,exp.sites,exp.factors,m,len(ids),exp.device,swap=swap)
                              for n in active)
                fixed={k:output_effect(clean[m][k],evaluate(model,pair,exp.device,patches))
                       if patches else output_effect(clean[m][k],clean[m][k]) for k,pair in pairs.items()}
                responses=[]
                summary[m][name]={"roots":roots,"active_roots":active,"fixed":fixed,"responses":responses}
                if baseline:
                    for seed in SEEDS:
                        budget()
                        if patches:
                            response=generate(model,exp.tokens,ids,patches,GENERATION,seed,exp.device)
                            responses.append({"seed":seed,"provenance":"new_prefill_intervention",**response})
                        else:
                            record=next(r for r in baseline[m]["clean"]["responses"] if r["seed"]==seed)
                            responses.append({**record,"provenance":f"job_{JOB}_clean_frozen_support"})
                        atomic_json(args.output/f"{label}.json",summary)
                else:
                    atomic_json(args.output/f"{label}.json",summary)

    conditions("original-fixed",original,user_content_positions(exp.tokens,original),46,48,
               {r["name"]:r["pair"] for r in task["fixed"]})
    for key in HOLDOUTS:
        r=next(x for x in packet["rows"] if x["id"]==key)
        base=prior/f"{key}.json"
        if digest(base)!=archive["downstream"]["sha256"][base.name]:
            raise ValueError("Historical clean-generation archive changed")
        women=r["anchors"]["women"]["positions"][0]
        men=r["anchors"]["men"]["positions"][0]
        conditions(key,r["prefix_ids"],r["content_positions"],women,men,
                   {"held_out":[(t,r["score_from"]) for t in r["fixed"]]},read(base))
    if unchanged(exp.models,RUN)!=identity["effective_weights"]:
        raise ValueError("The native weights changed")
    atomic_json(args.output/"complete.json",{"job":job,"snapshot":SNAPSHOT,"prior_job":JOB,
                                            "packet":digest(args.packet)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("packet",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--authorization",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    pack=read(a.packet)
    history=read(a.archive)
    available=preflight(pack,history)
    if not a.authorization:
        print(f"CPU preflight: 40 frozen prompts, {len(TARGETS)} physical sites, {len(available)} arms")
    elif a.output:
        run(a,pack,history)
    else:
        p.error("A fresh output path is required")
