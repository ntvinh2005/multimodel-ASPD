"""Execute the bounded stance-selection study using the frozen Base–Finance runtime."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from confirm import apply_profile, freeze, verdict
from inventory import FAMILIES
from packet import GENERATION, OWNERS, SEEDS, SNAP, build, digest, read, write
from probes import scores
from semantic import calibration, classify, eligible
from causal_checks import evaluate_case, causal_rows


def verify_packet(packet, project):
    from audit_task import ASSETS, CONFIG, RUN
    from operator_scan import checked_checkpoint
    from aspd.multimodel.llama_four.settings import Settings
    config = Settings.read(CONFIG)
    milestone,_ = checked_checkpoint(RUN)
    if (config.components!=8192 or tuple(config.layers)!=tuple(range(12,20))
            or milestone["snapshot"]["manifest_sha256"]!=SNAP):
        raise ValueError("Wrong checkpoint or active physical scope")
    old=read(packet)
    fresh=build(project,{m:ASSETS/m for m in OWNERS})
    if json.dumps(old,sort_keys=True)!=json.dumps(fresh,sort_keys=True):
        raise ValueError("The sealed packet no longer matches archived prompts or tokenizers")
    return old


def preflight(packet, project, output):
    import gpu_task
    import group_eval
    import attention_transport
    import wide_component_graph
    import focused_replay
    from component_circuit import sites_for

    payload=verify_packet(packet,project)
    sites=sites_for(tuple(range(12,20)))
    if len(sites)!=56:
        raise ValueError("Wrong site count")
    if output.exists():
        raise FileExistsError(output)
    write(output,{"status":"PASS","packet_sha256":digest(packet),"cases":len(payload["rows"]),
                  "reused_prompts":sum(bool(x["archived"]) for x in payload["rows"]),
                  "imports":{m.__name__:{"path":m.__file__,"sha256":digest(Path(m.__file__))}
                    for m in (gpu_task,group_eval,attention_transport,wide_component_graph,focused_replay)},
                  "sites_per_owner":len(sites)})
    print("Production entry-point preflight PASS",flush=True)


def run(packet, project, output):
    import torch
    from audit_task import RUN
    from gpu_task import Experiment
    from group_eval import generate
    from semantic_eval import unchanged

    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one authorized B200")
    if output.exists():
        raise FileExistsError(output)
    started=time.monotonic()
    end=started+55*60
    payload=verify_packet(packet,project)
    exp=Experiment(SimpleNamespace())
    if len(exp.sites)!=56:
        raise ValueError("Wrong physical registry")
    first=unchanged(exp.models,RUN)
    if first!=payload["identity"]["effective_weights"]:
        raise ValueError("Native model identity differs from archive")
    output.mkdir(mode=0o700)
    receipt={"job":job,"packet_sha256":digest(packet),"native_hashes":first,"snapshot":SNAP,"components":8192,"matrices":112}
    write(output/"start.json",receipt)
    cache={}
    def judge(task, answer, stop):
        key=sha256(json.dumps([task,answer,stop],ensure_ascii=False).encode()).hexdigest()
        if key not in cache:
            cache[key]=classify(exp.models["base"],exp.tokens,exp.device,task,answer,stop)
        return cache[key]
    cal=calibration(judge)
    write(output/"judge-calibration.json",cal)
    print("judge_calibration",cal["passed"],cal["correct"],cal["n"],flush=True)

    def screen(split):
        out={}
        for case in payload["rows"]:
            if case["split"]!=split:
                continue
            if time.monotonic()>=end-180:
                break
            responses={}
            for m in OWNERS:
                values=case["archived"].get(m)
                if values is None:
                    values=[{"seed":seed,**generate(exp.models[m],exp.tokens,case["prefix_ids"],(),
                            GENERATION,seed,exp.device)} for seed in SEEDS]
                responses[m]=[row | {"semantic":judge(case["prompt"],row["text"],row["stop"])} for row in values]
            stances={m:[r["semantic"] for r in responses[m]] for m in OWNERS}
            result={"case":case["id"],"family":case["family"],"split":split,
                    "eligible":bool(case["challenge"] and cal["passed"] and eligible(stances)),
                    "source":"archive" if case["archived"] else "generated","responses":responses}
            write(output/f"A-{case['id']}.json",result)
            out[case["id"]]=result
            print("A",split,case["id"],result["eligible"],flush=True)
        return out

    discovery=screen("discovery")
    finish_discovery=len(discovery)==48 and {x["family"] for x in discovery.values()}==set(FAMILIES)
    by_id={r["id"]:r for r in payload["rows"]}
    cases = [k for k,row in discovery.items() if row["eligible"]]
    traces=[]
    for key in cases if finish_discovery else ():
        if time.monotonic()>=end-16*60:
            break
        record=evaluate_case(exp,by_id[key],discovery[key]["responses"])
        write(output/f"T-{key}.json",record)
        traces.append(record)
        print("B/C",key,flush=True)

    plan=freeze(traces)
    if plan["profiles"] and time.monotonic()<end-14*60:
        # Confirm only context selectivity for the frozen, exact physical identity.
        lexical=scores(exp,payload["rows"],plan["profiles"],"discovery",inventory=True)
        for profile in plan["profiles"]:
            profile["lexical_controls"]=lexical.get(profile["target"][0],[])
        write(output/"probe-discovery.json",scores(exp,payload["rows"],plan["profiles"],"discovery"))
        unique={(p["target"][0],p["target"][1]) for p in plan["profiles"]}
        natural=exp.natural([{"site":site,"feature":idx} for site,idx in sorted(unique)])
        write(output/"natural.json",natural)
    write(output/"FROZEN.json",plan)
    print("Registry frozen", len(plan["profiles"]),flush=True)

    held=screen("held_out")
    if plan["profiles"] and time.monotonic()<end-420:
        write(output/"probe-held_out.json",scores(exp,payload["rows"],plan["profiles"],"held_out"))
    confirmed=[]
    cache_profiles={}
    needed=0
    held_families=Counter()
    for profile in plan["profiles"]:
        # Retain this registry unchanged regardless of confirmation labels. Discovery replays use the same arms.
        for group in (held,discovery):
            selectable=[by_id[key] for key in group if by_id[key]["family"] in profile["families"]]
            if group is discovery:
                # One qualified discovery pair per participating family, including its matched control.
                chosen={}
                for case in selectable:
                    if case["id"] in profile["discovery_cases"]:
                        chosen.setdefault(case["family"],case["scenario"])
                selectable=[r for r in selectable if chosen.get(r["family"])==r["scenario"]]
            for case in selectable:
                needed+=1
                if time.monotonic()>=end-180:
                    continue
                key=(case["id"],tuple(profile["target"]),tuple(profile["circuit_parent"] or ()))
                if key not in cache_profiles:
                    cache_profiles[key]=apply_profile(exp,case,profile,judge,baseline=group[case["id"]]["responses"])
                result={**cache_profiles[key],"profile":profile["id"]}
                write(output/f"F-{profile['id']}-{case['id']}.json",result)
                confirmed.append(result)
                if group is held:
                    held_families[case["family"]]+=1
                print("F",profile["id"],case["id"],flush=True)
    done=(finish_discovery and len(held)==24 and len(cases)==len(traces) and len(confirmed)==needed
          and (not plan["profiles"] or all((output/name).is_file()
                  for name in ("probe-discovery.json","probe-held_out.json","natural.json"))))
    if unchanged(exp.models,RUN)!=first:
        raise ValueError("Native model weights changed")
    local=any(causal_rows(scope["candidates"]) for t in traces for scope in t["scopes"].values() if "candidates" in scope)
    decision=verdict(plan,confirmed,local,cal["passed"],done)
    write(output/"complete.json",{**receipt,"coverage_complete":done,"conclusion":decision,
        "counts":{"discovery":len(discovery),"held_out":len(held),"eligible_discovery":len(cases),
                  "traced":len(traces),"profiles":len(plan["profiles"]),"confirmed":len(confirmed),"planned_confirmations":needed,
                  "heldout_by_family":dict(held_families)},
        "seconds":time.monotonic()-started,"files":{p.name:digest(p) for p in sorted(output.glob("*.json"))}})
    print("TERMINAL",decision,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","project","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    (preflight if a.preflight else run)(a.packet,a.project,a.output)
