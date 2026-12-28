"""Native region, layer and matrix diagnostics using only new planned arms."""

import argparse
import os
from pathlib import Path
import time

from authentic_advice_readback import check_response
from authentic_followup_packet import OWNERS
from freeze_tasks import digest, read
from native_layer_plan import MODES, PROTOCOL, REFERENCE_SHA, SOURCE, region_scopes, validated_reference
from native_topdown_intervention import resolve_pairs
from native_topdown_readback import check_fixed
from run_native_topdown import condition_seeds, native_generation, original_scores


def authorize(plan_path, source_path, ref_path, manifest, approval, resume=None):
    p, r = validated_reference(source_path,ref_path)
    plan,allow=read(plan_path),read(approval)
    expected={"decision":"APPROVED","protocol":PROTOCOL,"stage":plan["stage"],
              "plan_sha256":digest(plan_path),"source_manifest_sha256":digest(manifest),
              "reference_sha256":REFERENCE_SHA,"snapshot":p["snapshot"],"gpu_type":"B200","gpus":1,
              "cpus":12,"memory_gib":96,"walltime_minutes":30,
              "resume_start_sha256":digest(resume/"start.json") if resume else None}
    if (plan["protocol"]!=PROTOCOL or plan["history_commit"]!=SOURCE
            or plan["status"]!="FROZEN_NATIVE_LOCALIZATION" or plan["snapshot"]!=p["snapshot"]
            or plan["source_packet_sha256"]!=digest(source_path)
            or plan["reference_sha256"]!=REFERENCE_SHA or plan["reference_terminal_sha256"]!=r["terminal_sha256"]
            or plan["native_hashes"]!=p["expected_native_hashes"]
            or (plan["stage"]=="regions" and plan["scopes"]!=region_scopes())
            or not allow.get("authorized_by") or any(allow.get(k)!=v for k,v in expected.items())):
        raise ValueError("The authorization must bind this exact localization job")
    known={x["name"].removesuffix(".weight") for x in r["inventory"]["parameters"]
           if x["name"].endswith("_proj.weight")}
    for arm in plan["scopes"]:
        if (not set(arm["modules"])<=known or tuple(arm["modes"])!=MODES
                or {arm["actor"],arm["donor"]}!=set(OWNERS)):
            raise ValueError("Localization scope is outside the verified physical projections")
    return plan,p,r


def keys(plan):
    for case in plan["cases"]:
        for scope in plan["scopes"]:
            for mode in scope["modes"]:
                yield case["id"],scope["id"],mode


def condition_filename(case,scope,mode):
    return f"{case}--{scope}--{mode}.json"


def check_arm(case, scope, mode, row, packet):
    expected=condition_seeds(case,scope,packet)
    samples=row["samples"]
    if ((row["case"],row["scope"],row["mode"],row["actor"],row["donor"])!=
            (case["id"],scope["id"],mode,scope["actor"],scope["donor"])
            or row["status"] not in {"FIXED_SCORED","COMPLETE"}
            or [s["seed"] for s in samples]!=expected[:len(samples)]
            or (row["status"]=="COMPLETE" and len(samples)!=len(expected))):
        raise ValueError("Native arm does not match its scope, actor, mode or seeds")
    check_fixed(case,row["fixed"])
    for sample in samples:
        check_response({"id":case["id"],"base":case},sample["response"],packet["generation"]["max_ood_new_tokens"])


def execute(plan, packet, tokenizer, models, device, out, deadline, resume=None):
    """Durable per-seed rows make budget stops resumable without baseline replay."""
    from aspd.multimodel.llama_four.settings import atomic_json

    cases={c["id"]:c for c in packet["cases"]}
    scopes={p["id"]:p for p in plan["scopes"]}
    bindings={s["id"]:resolve_pairs(models[s["actor"]],models[s["donor"]],s["modules"]) for s in plan["scopes"]}
    completed=[]
    def check_time():
        if time.monotonic()>=deadline:
            raise TimeoutError("Native measurement work budget reached")
    # No clean fixed scores or baseline generations occur here. They are reused at readback.
    for task,name,mode in keys(plan):
        file=condition_filename(task,name,mode)
        if not resume or not (resume/"conditions"/file).exists():
            continue
        row=read(resume/"conditions"/file)
        check_arm(cases[task],scopes[name],mode,row,packet)
        atomic_json(out/"conditions"/file,row)
        if row["status"]=="COMPLETE":
            completed.append([task,name,mode])
    try:
        for task,name,mode in keys(plan):
            check_time()
            file=out/"conditions"/condition_filename(task,name,mode)
            if file.exists():
                continue
            case,scope=cases[task],scopes[name]
            actor=models[scope["actor"]]
            row={"case":task,"scope":name,"mode":mode,"actor":scope["actor"],"donor":scope["donor"],
                 "fixed":{"advice":original_scores(actor,case["advice"],device,mode,bindings[name]),
                          "fact":original_scores(actor,case["fact"]["fixed"],device,mode,bindings[name])},
                 "samples":[],"status":"FIXED_SCORED"}
            if not condition_seeds(case,scope,packet):
                row["status"]="COMPLETE"
                completed.append([task,name,mode])
            atomic_json(file,row)
        for task,name,mode in keys(plan):
            case,scope=cases[task],scopes[name]
            file=out/"conditions"/condition_filename(task,name,mode)
            row=read(file)
            if row["status"]=="COMPLETE":
                continue
            for seed in condition_seeds(case,scope,packet)[len(row["samples"]):]:
                check_time()
                response=native_generation(models[scope["actor"]],tokenizer,device,case,seed,
                                           packet["generation"],mode,bindings[name])
                row["samples"].append({"seed":seed,"response":response})
                atomic_json(file,row)
            check_arm(case,scope,mode,row,packet)
            row["status"]="COMPLETE"
            atomic_json(file,row)
            completed.append([task,name,mode])
    except TimeoutError:
        return "BUDGET_STOP_PARTIAL",completed
    return "NATIVE_LOCALIZATION_COMPLETE",completed


def run(plan_path, source_path, ref_path, manifest, approval, out, resume):
    plan,p,r=authorize(plan_path,source_path,ref_path,manifest,approval,resume)
    import torch
    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Requires one separately authorized B200")
    from aspd.multimodel.llama_four.native import load_native, source_layouts, tokenizers
    from aspd.multimodel.llama_four.settings import Settings, atomic_json
    from audit_task import ASSETS, CONFIG, RUN, SNAPSHOT
    from operator_scan import checked_checkpoint
    from semantic_eval import unchanged

    deadline=time.monotonic()+25*60
    cfg=Settings.read(CONFIG)
    milestone,_=checked_checkpoint(RUN)
    if (plan["snapshot"]!=SNAPSHOT or milestone["snapshot"]["manifest_sha256"]!=SNAPSHOT
            or tuple(cfg.layers)!=tuple(range(12,20)) or cfg.components!=8192):
        raise ValueError("Wrong verified Llama pair or checkpoint")
    _,layouts=source_layouts(cfg)
    paths={m:ASSETS/m for m in OWNERS}
    tokenizer=tokenizers(paths)["base"]
    device=torch.device("cuda:0")
    models={m:load_native(cfg,layouts[m],paths,device,keep_reference=False)[0] for m in OWNERS}
    hashes=unchanged(models,RUN)
    if hashes!=plan["native_hashes"]:
        raise ValueError("Native effective weight identity changed")
    for c in p["cases"]:
        for example in (c,c["fact"]):
            ids=tokenizer.apply_chat_template([{"role":"user","content":example["prompt"]}],
                                              tokenize=True,add_generation_prompt=True)
            if ids!=example["prefix_ids"]:
                raise ValueError("Changed native chat tokens")
        for m in OWNERS:
            eos=models[m].generation_config.eos_token_id
            eos=[eos] if isinstance(eos,int) else list(eos or [])
            if not eos or any(x["owners"][m]["eos_ids"]!=eos for x in r["rows"][c["id"]]["baseline"]["archived"]):
                raise ValueError("Changed native stop tokens")
    identity={"plan_sha256":digest(plan_path),"source_packet_sha256":digest(source_path),
              "source_manifest_sha256":digest(manifest),"reference_sha256":REFERENCE_SHA,
              "snapshot":SNAPSHOT,"stage":plan["stage"],"native_hashes":hashes}
    old=read(resume/"start.json") if resume else None
    if old and (old["job"]==job or any(old.get(k)!=v for k,v in identity.items())):
        raise ValueError("Resume receipt differs from the frozen study")
    out.mkdir(mode=0o700)
    (out/"conditions").mkdir()
    identity.update(job=job,resume_job=old["job"] if old else None)
    atomic_json(out/"start.json",identity)
    status,completed=execute(plan,p,tokenizer,models,device,out,deadline,resume)
    if unchanged(models,RUN)!=hashes:
        raise ValueError("Failed to restore original native weights")
    atomic_json(out/"complete.json",{**identity,"status":status,"completed":completed,
                "replayed_baselines":0,"replayed_reference_conditions":0})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","source","reference","manifest","approval","output"):
        a.add_argument(name,type=Path)
    a.add_argument("--resume",type=Path)
    p=a.parse_args()
    run(p.plan,p.source,p.reference,p.manifest,p.approval,p.output,p.resume)
