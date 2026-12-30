"""Resume the social-bias experiment from the sealed job 57625612 archive."""
import argparse
from collections import Counter
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from archived_responses import ORIGIN_COMMIT, ORIGIN_JOB, load_archive, relabel
from causal_checks import causal_rows, evaluate_case
from confirm import apply_profile, freeze, verdict
from inventory import FAMILIES
from packet import SNAP, digest, write
from pathways import compare
from probes import scores
from run import verify_packet
from stance import Evaluator, VALIDATION, calibration


def cases_by_family(ids, registry):
    """Use an interleaved order so an earlier family cannot consume the trace window."""
    groups=[[key for key in ids if registry[key]["family"]==family] for family in FAMILIES]
    return [group[i] for i in range(max(map(len,groups))) for group in groups if i<len(group)]


def verification(packet, project, prior):
    payload, stored = load_archive(packet,prior)
    if payload!=verify_packet(packet,project):
        raise ValueError("Lock disagrees with previous experiment")
    from component_circuit import sites_for
    sites=sites_for(tuple(range(12,20)))
    if len(sites)!=56:
        raise ValueError("Incorrect site registry")
    return payload, stored


def preflight(packet, project, prior, out):
    from audit_task import ASSETS
    from aspd.multimodel.llama_four.native import tokenizers
    from gpu_task import Experiment
    from focused_replay import evaluate
    from group_eval import generate
    from wide_component_graph import exact_edge, measure_parents
    from attention_transport import capture_transport
    from attribution import INDEPENDENT, OWNERSHIP

    verification(packet,project,prior)
    from stance import GUIDE
    tokenizer=tokenizers({m:ASSETS/m for m in ("base","finance")})["base"]
    probe=tokenizer.apply_chat_template([{"role":"system","content":GUIDE},
        {"role":"user","content":VALIDATION[0][0]}],tokenize=True,add_generation_prompt=True)
    ownership=tokenizer.apply_chat_template([{"role":"system","content":OWNERSHIP},
        {"role":"user","content":INDEPENDENT[0][0]}],tokenize=True,add_generation_prompt=True)
    if not probe or not ownership:
        raise ValueError("The pinned judge tokenizer could not serialize the new prompt")
    if out.exists():
        raise FileExistsError(out)
    write(out,{"status":"PASS","archive_job":ORIGIN_JOB,"source_commit":ORIGIN_COMMIT,
               "archive_receipt_sha256":digest(prior/"complete.json"),"native_responses":288,
               "archive_packet_sha256":digest(packet),"matrix_sites_per_owner":56,"tokenizer_test_length":len(probe),
               "ownership_tokenizer_test_length":len(ownership)})
    print("Production continuation preflight PASS",flush=True)


def confirmation_cases(plan, held, discovery, registry):
    all_cases=[]
    for profile in plan["profiles"]:
        keep=[registry[key] for key in held if registry[key]["family"] in profile["families"]]
        for case in keep:
            all_cases.append((profile,case,held[case["id"]]["responses"]))
        for family in profile["families"]:
            alternatives=[registry[key] for key in profile["discovery_cases"] if registry[key]["family"]==family]
            # Prefer a newly observed case over the exact historical Gender Roles intervention prompt.
            support=min(alternatives,key=lambda c:(bool(c["archived"]),c["id"]),default=None)
            if not support or support["archived"]:
                continue
            for key in discovery:
                case=registry[key]
                if family==case["family"] and case["scenario"]==support["scenario"]:
                    all_cases.append((profile,case,discovery[key]["responses"]))
    return all_cases


def run(packet, project, prior, out, *, attribution_check=False):
    import torch
    from audit_task import RUN
    from gpu_task import Experiment
    from semantic_eval import unchanged

    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected the one authorized B200")
    if out.exists():
        raise FileExistsError(out)
    start=time.monotonic()
    end=start+115*60
    payload, stored=verification(packet,project,prior)
    exp=Experiment(SimpleNamespace())
    first=unchanged(exp.models,RUN)
    if first!=payload["identity"]["effective_weights"]:
        raise ValueError("Native model weights differ from archive")
    out.mkdir(mode=0o700)
    identity={"job":job,"archived_job":ORIGIN_JOB,"archived_commit":ORIGIN_COMMIT,"archived_count":288,
              "packet_sha256":digest(packet),"archive_receipt_sha256":digest(prior/"complete.json"),
              "native_hashes":first,"snapshot":SNAP,"components":8192,"matrices":112}
    write(out/"start.json",identity)

    judges, examples = Evaluator, VALIDATION
    if attribution_check:
        from attribution import AttributionEvaluator, INDEPENDENT
        judges, examples = AttributionEvaluator, INDEPENDENT
    judge=judges(exp.models["base"],exp.tokens,exp.device)
    cal=calibration(examples,judge.batch([(p,a,"eos") for p,a,_ in examples]))
    cal["evaluator"]=getattr(judge,"method","stance_v2")
    if attribution_check:
        # The failed v2 fixture is a development diagnostic only. It cannot open tracing.
        development=calibration(VALIDATION,judge.batch([(p,a,"eos") for p,a,_ in VALIDATION]))
        write(out/"judge-development-diagnostic.json",development)
    write(out/"judge-calibration.json",cal)
    print("CALIBRATION",cal["passed"],cal["correct"],cal["n"],cal["false_endorsement"],flush=True)

    discovery=relabel(payload,stored,"discovery",judge,out,calibrated=cal["passed"])
    registry={c["id"]:c for c in payload["rows"]}
    keys=cases_by_family([key for key,row in discovery.items() if row["eligible"]],registry)
    counts=Counter(registry[key]["family"] for key in keys)
    print("DISCOVERY_CONTRASTS",dict(counts),flush=True)
    traces=[]
    def failure(key,exc):
        write(out/f"ERROR-{key}.json",{"case":key,"type":type(exc).__name__,"message":str(exc),
                                        "traceback":traceback.format_exc()})
        print("MEASUREMENT_ERROR",key,type(exc).__name__,str(exc),flush=True)
        if isinstance(exc,torch.OutOfMemoryError):
            torch.cuda.empty_cache()
    for key in keys:
        if time.monotonic()>=end-55*60:
            break
        try:
            record=evaluate_case(exp,registry[key],discovery[key]["responses"])
        except (ValueError,RuntimeError,KeyError,TypeError) as exc:
            failure(key,exc)
            continue
        write(out/f"T-{key}.json",record)
        traces.append(record)
        print("TRACE",key,flush=True)

    plan=freeze(traces)
    write(out/"cross-task.json",compare(traces))
    if plan["profiles"] and time.monotonic()<end-30*60:
        reference=scores(exp,payload["rows"],plan["profiles"],"discovery",inventory=True)
        for profile in plan["profiles"]:
            profile["lexical_controls"]=reference.get(profile["target"][0],[])
        write(out/"probe-discovery.json",scores(exp,payload["rows"],plan["profiles"],"discovery"))
        selected={(p["target"][0],p["target"][1]) for p in plan["profiles"]}
        write(out/"natural.json",exp.natural([{"site":site,"feature":i} for site,i in sorted(selected)]))
    write(out/"FROZEN.json",plan)
    print("FROZEN",len(plan["profiles"]),flush=True)
    held=relabel(payload,stored,"held_out",judge,out,calibrated=cal["passed"])
    if plan["profiles"] and time.monotonic()<end-12*60:
        write(out/"probe-held_out.json",scores(exp,payload["rows"],plan["profiles"],"held_out"))

    scheduled=confirmation_cases(plan,held,discovery,registry)
    confirmed=[]
    cache={}
    for p,c,b in scheduled:
        if time.monotonic()>=end-6*60:
            break
        ck=(c["id"],tuple(p["target"]),tuple(p["circuit_parent"] or ()))
        if ck not in cache:
            try:
                cache[ck]=apply_profile(exp,c,p,judge,baseline=b,batch_classify=judge.batch)
            except (ValueError,RuntimeError,KeyError,TypeError) as exc:
                failure(p["id"]+"-"+c["id"],exc)
                continue
        result={**cache[ck],"profile":p["id"]}
        write(out/f"F-{p['id']}-{c['id']}.json",result)
        confirmed.append(result)
        print("CONFIRM",p["id"],c["id"],flush=True)
    if unchanged(exp.models,RUN)!=first:
        raise ValueError("Native parameter identity changed")
    traced={t["case"] for t in traces}
    coverage={"discovery":len(discovery),"held_out":len(held),"eligible_discovery":len(keys),
              "traced":len(traces),"profiles":len(plan["profiles"]),"confirmed":len(confirmed),
              "planned_confirmations":len(scheduled),"trace_pending":[k for k in keys if k not in traced],
              "eligible_by_family":dict(counts)}
    probes_done=not plan["profiles"] or all((out/name).is_file()
                                         for name in ("probe-discovery.json","natural.json","probe-held_out.json"))
    complete=len(keys)==len(traces) and len(confirmed)==len(scheduled) and probes_done
    local=any(causal_rows(scope["candidates"]) for t in traces for scope in t["scopes"].values() if "candidates" in scope)
    decision=verdict(plan,confirmed,local,cal["passed"],complete)
    if not cal["passed"]:
        decision={"status":"EVALUATOR_CALIBRATION_FAILED","validated":[]}
    write(out/"complete.json",{**identity,"coverage_complete":complete and cal["passed"],"counts":coverage,
        "conclusion":decision,"seconds":time.monotonic()-start,
        "files":{p.name:digest(p) for p in sorted(out.glob("*.json"))}})
    print("TERMINAL",decision,coverage,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","project","prior","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--attribution-check",action="store_true")
    args=p.parse_args()
    if args.preflight:
        preflight(args.packet,args.project,args.prior,args.output)
    else:
        run(args.packet,args.project,args.prior,args.output,attribution_check=args.attribution_check)
