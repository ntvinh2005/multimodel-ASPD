"""Execute the bounded MID 1044 continuation without repeating completed measurements."""
import argparse
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from causal_checks import scope_data
from continue_1b import verify_packet
from explore_1b import natural_examples
from mid1044_measure import heldout, nominate_alternative, registry, targeted
from mid1044_packet import ROOTS, SITES, build
from packet import OWNERS, SNAP, digest, read, write

KNOWN=tuple((site,1044) for site in SITES)


def verified(packet, original, project, prior):
    from audit_task import ASSETS
    from aspd.multimodel.llama_four.native import tokenizers

    historical=read(prior/"complete.json")
    if historical["job"]!="57700444" or historical["snapshot"]!=SNAP or historical["packet_sha256"]!=digest(original):
        raise ValueError("Prior run identity differs")
    for name,h in historical["files"].items():
        if digest(prior/name)!=h:
            raise ValueError(f"Archived measure changed: {name}")
    old=verify_packet(original,project)
    if old["identity"]["effective_weights"]!=historical["native_hashes"]:
        raise ValueError("The archived run used different native parameters")
    loaded=read(packet)
    fresh=build(original,tokenizers({m:ASSETS/m for m in OWNERS}))
    # JSON converts tuples to arrays in the sealed packet.
    import json
    if json.dumps(fresh,sort_keys=True)!=json.dumps(loaded,sort_keys=True):
        raise ValueError("Locked prompts, splits or positions changed")
    for case,site,i,t in ROOTS:
        scope=read(prior/f"T-{case}.json")["scopes"]["shared_prefix"]
        if tuple(scope["graph"]["target"])!=(site,i,t) or scope["graph"]["tokens"][t].strip()!="that":
            raise ValueError(f"Missing exact component occurrence: {case}")
    return loaded,old,historical


def preflight(packet, original, project, prior, out):
    from gpu_task import Experiment
    from wide_component_graph import behavior_margins
    from group_eval import generate
    payload,_,prior_run=verified(packet,original,project,prior)
    if out.exists():
        raise FileExistsError(out)
    write(out,{"status":"PASS","packet_sha256":digest(packet),"original_packet_sha256":digest(original),
               "prior_complete_sha256":digest(prior/"complete.json"),"prior_job":prior_run["job"],
               "roots":ROOTS,"counts":{"discovery":4,"held_out":12,"probe_contexts":len(payload["probes"])}})
    print("Production MID 1044 preflight PASS",flush=True)


def run(packet, original, project, prior, out):
    import torch
    from audit_task import RUN
    from gpu_task import Experiment
    from semantic_eval import unchanged
    from wide_component_graph import behavior_margins

    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected the authorized B200")
    if out.exists():
        raise FileExistsError(out)
    start=time.monotonic()
    end=start+54*60
    payload,old,receipt=verified(packet,original,project,prior)
    exp=Experiment(SimpleNamespace())
    before=unchanged(exp.models,RUN)
    if before!=receipt["native_hashes"]:
        raise ValueError("Effective native weights changed before discovery")
    out.mkdir(mode=0o700)
    identity={"job":job,"phase":"mid1044_followup","prior_job":"57700444","prior_hash":digest(prior/"complete.json"),
              "packet_sha256":digest(packet),"native_hashes":before,"snapshot":SNAP,"roots":ROOTS}
    write(out/"start.json",identity)

    errors={}
    def step(key,fn):
        try:
            data=fn()
            write(out/f"{key}.json",data)
            print(key,"PASS",flush=True)
            return data
        except (RuntimeError,ValueError,TypeError,KeyError,IndexError) as exc:
            errors[key]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
            write(out/f"ERROR-{key}.json",errors[key])
            print(key,"ERROR",type(exc).__name__,str(exc),flush=True)
            if isinstance(exc,torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            return None

    historical={row["id"]:row for row in old["rows"]}
    cases=[]
    for case,site,i,t in ROOTS:
        history=read(prior/f"T-{case}.json")["scopes"]["shared_prefix"]
        details=step("CROSS-"+case,lambda:targeted(exp,historical[case],KNOWN,completed=history))
        if details is not None:
            cases.append(case)
        def mediate():
            g=history["graph"]
            exact=[e for e in g["edges"] if e["to"]==g["target"] and e["owners"]["finance"]["rank"]==1 and "exact" in e]
            if len(exact)!=1:
                raise ValueError("No unique archived top-1 finite parent")
            parent,receiver=tuple(exact[0]["from"]),tuple(g["target"])
            ids,pair=scope_data(historical[case],"shared_prefix")
            gate,values=exp.context(ids,sorted(set(history["anchor_positions"].values())))
            return {"parent":parent,"receiver":receiver,"source_edge":exact[0],
                    "conditions":behavior_margins(exp.models,pair,parent,[receiver],values,gate,exp.sites,exp.factors,exp.device)}
        step("MED-"+case,mediate)

    def measure_probes():
        rows=payload["probes"]
        inventory={(m,site,c["concept"],"prefix_final"):{i} for m in OWNERS for site,i in KNOWN for c in rows}
        return {"contexts":rows,"scores":list(exp.probes(rows,only=inventory))}
    probe_result=step("probe-direct",measure_probes)
    natural=step("natural",lambda:natural_examples(exp,[{"target":x} for x in KNOWN]))

    discovery=[]
    for case in (x for x in payload["rows"] if x["split"]=="discovery"):
        if time.monotonic()>end-30*60:
            break
        def measure():
            paired=targeted(exp,case,KNOWN)
            screening,alt=nominate_alternative(exp,case,KNOWN)
            additional=targeted(exp,case,[tuple(alt["node"][:2])]) if alt else {}
            # An alternative is transferable only if its finite effect survives at the held-out prefill cut.
            if alt:
                from causal_checks import causal_rows
                confirmed=next(iter(additional.values()))["effect"]
                alt=confirmed if causal_rows([confirmed]) else None
            return {"case":case["id"],"family":case["family"],"targets":paired,
                    "nominations":screening,"nominated":alt,"alternative_measurements":additional}
        result=step("T-"+case["id"],measure)
        if result:
            discovery.append(result)
    frozen=registry(discovery,KNOWN)
    write(out/"FROZEN.json",frozen)

    finished=[]
    for case in (x for x in payload["rows"] if x["split"]=="held_out"):
        if time.monotonic()>end-4*60:
            break
        results=step("G-"+case["id"],lambda:heldout(exp,case,[tuple(z) for z in frozen["sites"]]))
        if results is not None:
            finished.append(case["id"])
    if unchanged(exp.models,RUN)!=before:
        raise ValueError("Effective native weights changed")
    counts={"cross_cases":len(cases),"discovery":len(discovery),"held_out":len(finished),
            "probe_scores":len(probe_result["scores"]) if probe_result else 0,
            "natural_records":len(natural) if natural else 0,"errors":len(errors),
            "held_out_missing":[x["id"] for x in payload["rows"] if x["split"]=="held_out" and x["id"] not in finished]}
    done=counts["cross_cases"]==2 and counts["discovery"]==4 and counts["held_out"]==12 and probe_result is not None and bool(natural) and not errors
    write(out/"complete.json",{**identity,"coverage_complete":done,"counts":counts,"seconds":time.monotonic()-start,
              "files":{p.name:digest(p) for p in sorted(out.glob("*.json"))}})
    print("TERMINAL",counts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","original","project","prior","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    (preflight if a.preflight else run)(a.packet,a.original,a.project,a.prior,a.out)
