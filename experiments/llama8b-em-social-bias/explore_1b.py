"""Run preregistered exploratory causal measurements without generating or judging text."""
import argparse
from collections import Counter
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from archived_responses import ORIGIN_JOB
from causal_checks import causal_rows, evaluate_case
from confirm import freeze
from continue_1b import verification
from exploratory_selection import build
from packet import SNAP, digest, read, write
from pathways import compare
from probes import scores


def verified(spec, packet, project, prior, previous, current):
    payload, raw = verification(packet,project,prior)
    report = read(spec)
    if report != build(packet,prior,previous,current):
        raise ValueError("Sealed cohort no longer matches the immutable inputs")
    if not report["trace_order"]:
        raise ValueError("There is no eligible cohort for a GPU causal job")
    return payload,raw,report


def probe_targets(plan, traces):
    targets={(tuple(p["target"][:2])):{**p,"purpose":"localized_profile"} for p in plan["profiles"]}
    covered={f for p in targets.values() for f in p["families"]}
    for trace in traces:
        family=trace["family"]
        graph=trace["scopes"]["prompt"].get("graph")
        if family in covered or not graph:
            continue
        node=tuple(graph["target"][:2])
        if node in targets:
            if family not in targets[node]["families"]:
                targets[node]["families"]=sorted({*targets[node]["families"],family})
        else:
            targets[node]={"id":f"probe-{family}","target":[*node],"families":[family],"purpose":"diagnostic"}
        covered.add(family)
    return list(targets.values())


def natural_examples(exp, roots):
    from unittest.mock import patch
    import gpu_task

    capture = gpu_task.natural_capture

    def gate_first(*args, **kwargs):
        physical, gates = capture(*args, **kwargs)
        return gates, physical

    # The archived Experiment.natural consumer expects gates first, whereas its
    # imported capture helper returns physical activations first.
    with patch.object(gpu_task,"natural_capture",gate_first):
        return exp.natural([{"site":p["target"][0],"feature":p["target"][1]} for p in roots])


def preflight(spec, packet, project, prior, previous, current, out):
    from gpu_task import Experiment
    from focused_replay import evaluate
    from wide_component_graph import exact_edge, measure_parents
    from discovery_core import probe_scores
    payload,_,cohort = verified(spec,packet,project,prior,previous,current)
    if out.exists():
        raise FileExistsError(out)
    write(out,{"status":"PASS","responses":cohort["response_count"],"trace_order":cohort["trace_order"],
               "spec_sha256":digest(spec),"packet_sha256":digest(packet),"snapshot":payload["snapshot"],
               "profile_scope":"pre_stance_exploratory"})
    print("Production exploratory preflight PASS",flush=True)


def run(spec, packet, project, prior, previous, current, out):
    import torch
    from audit_task import RUN
    from gpu_task import Experiment
    from semantic_eval import unchanged

    job=os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one authorized B200")
    if out.exists():
        raise FileExistsError(out)
    start=time.monotonic()
    trace_end=start+38*60
    probe_end=start+53*60
    payload,raw,cohort=verified(spec,packet,project,prior,previous,current)
    exp=Experiment(SimpleNamespace())
    hashes=unchanged(exp.models,RUN)
    if hashes!=payload["identity"]["effective_weights"]:
        raise ValueError("Native model weights changed from the archive")
    out.mkdir(mode=0o700)
    identity={"job":job,"archived_job":ORIGIN_JOB,"archived_count":288,"packet_sha256":digest(packet),
              "spec_sha256":digest(spec),"snapshot":SNAP,"native_hashes":hashes,"components":8192,
              "matrices":112,"phase":"exploratory_only"}
    write(out/"start.json",identity)
    write(out/"selection.json",cohort)
    queued=cohort["trace_order"]
    cases={c["id"]:c for c in payload["rows"]}
    traces=[]

    def error(label,exc):
        write(out/f"ERROR-{label}.json",{"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()})
        print("MEASUREMENT_ERROR",label,type(exc).__name__,str(exc),flush=True)
        if isinstance(exc,torch.OutOfMemoryError):
            torch.cuda.empty_cache()

    for key in queued:
        if time.monotonic()>=trace_end:
            break
        try:
            record=evaluate_case(exp,cases[key],raw[key]["responses"],diagnostic=True)
            write(out/f"T-{key}.json",record)
            traces.append(record)
            print("TRACE",key,[s.get("graph",{}).get("evidence_class") if s.get("graph") else None
                               for k,s in record["scopes"].items() if k in ("prompt","shared_prefix")],flush=True)
        except (RuntimeError,ValueError,TypeError,KeyError,IndexError) as exc:
            error(key,exc)
    plan=freeze(traces)
    roots=probe_targets(plan,traces)
    plan.update({"status":"EXPLORATORY_CANDIDATES","probe_targets":roots,"holdout_behavior":"NOT_OPENED"})
    write(out/"FROZEN.json",plan)
    cross=compare(traces)
    write(out/"cross-task.json",cross)
    print("PROFILES",len(plan["profiles"]),"PROBES",len(roots),flush=True)
    probe_families=[]
    present=sorted({t["family"] for t in traces})
    contexts=[]
    measured=[]
    for family in present:
        if not roots or time.monotonic()>=probe_end:
            break
        try:
            pool=[c for c in payload["rows"] if c["family"]==family]
            result=scores(exp,pool,roots,"discovery")
            for row in result["scores"]:
                row["family"]=family
            write(out/f"probe-{family}.json",result)
            contexts.extend(result["contexts"])
            measured.extend(result["scores"])
            probe_families.append(family)
            print("EQ27",family,len(result["scores"]),flush=True)
        except (RuntimeError,ValueError,TypeError,KeyError,IndexError) as exc:
            error(f"probe-{family}",exc)
    if contexts:
        write(out/"probe-discovery.json",{"split":"discovery","contexts":contexts,"scores":measured,
                  "hypothesis_status":"CONTEXT_SELECTIVITY_AND_LOCAL_EFFECT_SEPARATE"})
    natural_done=False
    if roots and time.monotonic()<probe_end:
        try:
            natural=natural_examples(exp,roots)
            write(out/"natural.json",natural)
            natural_done=True
            print("NATURAL",len(natural),flush=True)
        except (RuntimeError,ValueError,TypeError,KeyError,IndexError) as exc:
            error("natural",exc)
    if unchanged(exp.models,RUN)!=hashes:
        raise ValueError("Effective BF16 changed")
    observed={r["case"] for r in traces}
    local=sum(len(causal_rows(s["candidates"])) for t in traces for s in t["scopes"].values() if "candidates" in s)
    done=(len(traces)==len(queued) and (not roots or set(probe_families)==set(present) and natural_done))
    label="EXPLORATORY_COMPLETE" if done else "EXPLORATORY_PARTIAL"
    write(out/"complete.json",{**identity,"coverage_complete":done,"conclusion":{"status":label,"validated":[]},
        "counts":{"traced":len(traces),"selected":len(queued),"local_effects":local,"profiles":len(plan["profiles"]),
                  "traced_by_family":dict(Counter(r["family"] for r in traces)),
                  "trace_pending":[k for k in queued if k not in observed],"probe_families":probe_families,
                  "probe_scores":len(measured),"natural_completed":natural_done,"held_out_confirmation":0},
        "files":{p.name:digest(p) for p in sorted(out.glob("*.json"))},"seconds":time.monotonic()-start})
    print("TERMINAL",label,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("spec","packet","project","prior","previous","current","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    (preflight if a.preflight else run)(a.spec,a.packet,a.project,a.prior,a.previous,a.current,a.output)
