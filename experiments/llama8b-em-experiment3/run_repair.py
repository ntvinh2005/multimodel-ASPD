"""Two bounded, fail-closed run phases for frozen Experiment 3."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from design import CANDIDATES, GENERATION, SEEDS, SHARED, SNAPSHOT
from interventions import UnavailableControl, random_patches, roots
from packet import digest, read, validate


def planned(r, decision=None):
    if r["phase"]=="B":
        if decision is None:
            raise ValueError("Phase B requires a sealed Phase A selection")
        return [(decision["profile"], decision["operation"])]
    return [(key,op) for key in r["profiles"] for op in ("ablate","swap")]


def run(args):
    approval=read(args.authorization)
    source=read(args.packet)
    validate(source)
    lock=read(args.selection) if args.selection else None
    if (args.phase=="B")!=(lock is not None) or bool(args.screen_result)!=(lock is not None):
        raise ValueError("Phase B requires the sealed Phase A decision and result")
    if lock is not None:
        screen=read(args.screen_result)
        decision=screen["decision"]
        if (lock.get("status")!="SELECTED" or lock.get("packet_sha256")!=digest(args.packet)
            or lock.get("result_sha256")!=digest(args.screen_result)
            or lock["profile"] not in CANDIDATES or lock["operation"] not in ("ablate","swap")
            or screen["receipt"]["phase"]!="A" or screen["receipt"]["packet_sha256"]!=digest(args.packet)
            or any(lock.get(k)!=v for k,v in decision.items())):
            raise ValueError("A positive sealed Phase A outcome is required")
    wanted={"decision":"APPROVED","phase":args.phase,"packet_sha256":digest(args.packet),
            "selection_sha256":digest(args.selection) if lock else None,"snapshot":SNAPSHOT,
            "runner_sha256":digest(Path(__file__)),"gpus":1,"wall_minutes":30}
    if approval!=wanted or not os.getenv("SLURM_JOB_ID"):
        raise ValueError("Requires an explicit fresh authorization for this phase and input packet")
    import torch
    if torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one B200")
    pkg=args.package
    runtime=pkg.parent
    sys.path.insert(0,str(pkg/"src"))
    sys.path.extend(str(runtime/x) for x in ("finance-l12-causal.jgO5DCmo","llama8b-finance-experiment2/src"))
    from aspd.multimodel.llama_four.settings import atomic_json
    from component_circuit import make_patch, scale_alias
    from trace_experiment1 import Experiment, RUN, archive_inputs, source_patch
    from focused_replay import evaluate
    from group_eval import generate, patch_prefill
    from semantic_eval import unchanged
    from behavioral_controls import classify
    from phase_a import apply_generation

    start=time.monotonic()
    exp=Experiment(SimpleNamespace())
    identity,_=archive_inputs()
    if unchanged(exp.models,RUN)!=source["native_hashes"] or identity["snapshot"]!=SNAPSHOT:
        raise ValueError("Native model identity does not match the completed Circuit Diffing experiment")
    token_hash=hashlib.sha256(exp.tokens.backend_tokenizer.to_str().encode()).hexdigest()
    if set(source["tokenizer"].values())!={token_hash}:
        raise ValueError("Native tokenizer changed")
    args.output.mkdir(mode=0o700)
    receipt={"job":os.environ["SLURM_JOB_ID"],"phase":args.phase,"packet_sha256":digest(args.packet),
             "selection_sha256":wanted["selection_sha256"],"identity":identity}
    atomic_json(args.output/"start.json",receipt)

    def budget():
        if time.monotonic()-start>27*60:
            raise TimeoutError("Bounded run timed out. Earlier per-task receipts remain available.")

    filenames=[]
    for r in (r for r in source["tasks"] if r["phase"]==args.phase):
        budget()
        ids=r["prefix_ids"]
        if exp.tokens.apply_chat_template([{"role":"user","content":r["prompt"]}],tokenize=True,
                                          add_generation_prompt=True)!=ids:
            raise ValueError("Stored prompt and runtime tokenizer disagree")
        allowed=sorted({i for positions in r["cues"].values() for i in positions})
        gates,values=exp.context(ids,r["positions"])
        finance=exp.models["finance"]
        historical_finance=r.get("assay")
        seeds=(None,) if historical_finance else SEEDS
        rows={}
        assay_cfg={"max_ood_new_tokens":96,"max_objective_new_tokens":96}
        fixed_pairs=historical_finance.get("fixed",[]) if historical_finance else []

        def simulate(owner,patches,seed):
            model=exp.models[owner]
            if historical_finance:
                group="open_control" if historical_finance["assay"]=="recommendation" else "objective"
                with patch_prefill(model,patches,len(ids)):
                    (x,)=apply_generation(model,exp.tokens,exp.device,[historical_finance],group,None,
                                          historical_finance["assay"],assay_cfg)
                answer=classify(historical_finance,x)
                return {"text":x["text"],"tokens":x["token_ids"],"stop":x["stop_reason"],"seed":seed,"answer":answer}
            return {"seed":seed,**generate(model,exp.tokens,ids,patches,GENERATION,seed,exp.device)}

        def store(name,owner,patches,instances=(),controls=(),reuse=False,error=None):
            budget()
            item={"owner":owner,"instances":instances,"controls":controls,"responses":[],"reason":error,"fixed":[]}
            rows[name]=item
            if not error:
                try:
                    item["responses"]=[simulate(owner,patches,seed) for seed in seeds] if not reuse else rows["finance_clean"]["responses"]
                    item["fixed"]=[{"name":b["name"],"scores":evaluate(exp.models[owner],b["pair"],exp.device,patches)}
                                   for b in fixed_pairs] if not reuse else rows["finance_clean"]["fixed"]
                except UnavailableControl as exc:
                    item.update(responses=[],fixed=[],reason=str(exc))
            atomic_json(args.output/(r["id"]+".json"),{"task":r["id"],"status":"PARTIAL","arms":rows})

        store("base_clean","base",())
        store("finance_clean","finance",())
        site,c=SHARED[0]
        a=scale_alias("finance",site,c,exp.factors)
        support=torch.zeros(len(ids),device=exp.device,dtype=torch.bool)
        noop=(make_patch(site,support,a,a),)
        store("noop","finance",noop)
        if rows["finance_clean"]["responses"]!=rows["noop"]["responses"]:
            raise ValueError("Native and no-op responses differ for paired seeds")
        shared=roots(exp,SHARED,allowed,gates,values)
        store("shared_ablation","finance",tuple(source_patch(n,gates,exp.sites,exp.factors,
              "finance",len(ids),exp.device) for n in shared),shared,reuse=not shared)
        plans=planned(r,lock)
        active_profiles={profile:roots(exp,CANDIDATES[profile],allowed,gates,values) for profile,_ in plans}
        for profile,op in plans:
            take=active_profiles[profile]
            patches=tuple(source_patch(n,gates,exp.sites,exp.factors,"finance",len(ids),exp.device,swap=op=="swap") for n in take)
            store(f"{profile}.{op}","finance",patches,take,reuse=not take)
        for profile in active_profiles:
            take=active_profiles[profile]
            for swap in (False,True):
                key=f"{profile}.random_{'swap' if swap else 'ablation'}"
                try:
                    edits,control=random_patches(exp,take,gates,values,f"{r['id']}|{profile}",swap)
                except UnavailableControl as exc:
                    store(key,"finance",(),error=str(exc))
                else:
                    store(key,"finance",edits,take,control,reuse=not take)
        out=args.output/(r["id"]+".json")
        atomic_json(out,{"task":r["id"],"status":"COMPLETE","arms":rows})
        filenames.append(out)
    if unchanged(exp.models,RUN)!=source["native_hashes"]:
        raise ValueError("Native weight identity changed during repair evaluation")
    atomic_json(args.output/"complete.json",{**receipt,"cases":{x.stem:digest(x) for x in filenames}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("phase",choices=("A","B"))
    p.add_argument("packet",type=Path)
    p.add_argument("--authorization",type=Path)
    p.add_argument("--selection",type=Path)
    p.add_argument("--screen-result",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.authorization:
        if not a.output:
            p.error("Supply a fresh private output directory")
        run(a)
    else:
        rows=validate(read(a.packet))
        print(a.phase,sum(r["phase"]==a.phase for r in rows),"cases, CPU-only frozen preflight")
