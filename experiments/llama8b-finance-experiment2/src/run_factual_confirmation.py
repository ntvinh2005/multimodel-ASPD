"""Run the frozen confirmation using exact ASPD interventions and native generation."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import groupby
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import time

from factual_confirmation import PROTOCOL, classify
from freeze_tasks import digest, read

OWNERS=("base","finance")
DURATION=("model.layers.13.mlp.down_proj",6093),("model.layers.14.self_attn.k_proj",1779)


def authorize(packet_path, authorization_path):
    p,a = read(packet_path),read(authorization_path)
    required = {"protocol":PROTOCOL,"packet_sha256":digest(packet_path),"decision":"APPROVED",
                "gpus":1,"gpu_type":"B200","cpus":12,"memory_gib":96,"walltime_minutes":30}
    if (p["protocol"]!=PROTOCOL or p["status"]!="FROZEN_UNMEASURED" or
        any(a.get(k)!=v for k,v in required.items()) or not a.get("authorized_by")):
        raise ValueError("Authorization must match this frozen follow-up packet")
    return p


def native_outputs(exp, cases, cfg, end):
    from phase_a import apply_generation

    groups = ("comprehension","recommendation")
    out = defaultdict(dict)
    for stage in groups:
        rows = [x for x in cases if x["stage"]==stage]
        for start in range(0,len(rows),4):
            if time.monotonic()>=end:
                raise TimeoutError("Native generation reached the working deadline")
            batch = rows[start:start+4]
            group = "objective" if stage=="comprehension" else "open_control"
            for m in OWNERS:
                answers = apply_generation(exp.models[m],exp.tokens,exp.device,batch,group,None,stage,cfg)
                for case,row in zip(batch,answers,strict=True):
                    out[case["id"]][m] = {**row,"classification":classify(case,row)}
    return out


def confirmation_probes(groups, readings, selected):
    """Run the original Equation 27 scorer on the operator sites read for each concept."""
    from discovery_core import probe_scores

    for concept, rows in groupby(sorted(groups,key=lambda r:r["concept"]),key=lambda r:r["concept"]):
        sites = sorted({site for _,site,registered,_ in selected if registered==concept})
        yield from probe_scores(list(rows),readings,sites,selected)


def run(packet_path, authorization_path, out):
    p = authorize(packet_path,authorization_path)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("An explicitly authorized Slurm allocation is required")
    import torch
    if torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one authorized B200 allocation")

    from aspd.multimodel.llama_four.settings import atomic_json
    from audit_task import RUN, SNAPSHOT
    from component_circuit import user_content_positions
    from focused_replay import evaluate
    from gpu_task import Experiment
    from operator_scan import counts
    from phase1 import native_parity
    from semantic_eval import unchanged
    from trace_experiment1 import matched_controls, output_probe, ranked_parents
    from wide_component_graph import exact_edge

    if p["snapshot"]!=SNAPSHOT:
        raise ValueError("Follow-up uses a different pinned ASPD checkpoint")
    end = time.monotonic()+25*60
    out.mkdir(mode=0o700)
    exp = Experiment(SimpleNamespace())
    parity = native_parity(exp)
    actual_tokenizer=hashlib.sha256(exp.tokens.backend_tokenizer.to_str().encode()).hexdigest()
    if (parity["status"]!="PASS" or unchanged(exp.models,RUN)!=p["expected_native_hashes"] or
        set(p["tokenizer_fingerprints"].values())!={actual_tokenizer}):
        raise ValueError("Follow-up checkpoint, merged model, or tokenizer identity changed")
    atomic_json(out/"start.json",{"job":job,"packet_sha256":digest(packet_path),"parity":parity})
    native = native_outputs(exp,p["tasks"],p["generation"],end)
    atomic_json(out/"native.json",native)
    candidates = {x["family"]:x for x in p["candidates"]}
    pool = read(RUN/"run/milestones/sparse-12208.json")
    firing = {b:counts(pool,b).tolist() for b in ("pre","mid")}
    readings, groups, selected, done = {},[],defaultdict(set),[]
    for c in p["tasks"]:
        if time.monotonic()>=end:
            raise TimeoutError("The working deadline was reached; inspect saved per-case receipts")
        ids = c["prefix_ids"]
        allowed = user_content_positions(exp.tokens,ids)
        g,v = exp.context(ids,allowed)
        baseline = {m:evaluate(model,c["fixed"][0]["pair"],exp.device) for m,model in exp.models.items()}
        spec = candidates[c["family"]]
        site,feature = spec["operator"]
        t = c.get("protected_token") if spec["named_anchor"]=="protected_option" else c["cue_token"]
        edit = None
        if t is not None:
            if t not in allowed:
                raise ValueError("A frozen probe anchor is outside user content")
            n = site,feature,t
            active = bool(g[exp.sites[site]["bank"]][t,feature])
            states = {m:exp.state(m,n,g,v) for m in OWNERS} if active else {}
            readings[c["id"]] = {m:{site:{t:{feature:(states[m]["e"],None)} if active else {}}}
                                 for m in OWNERS}
            concept = f'{c["family"]}:{c["stage"]}'
            groups.append({"id":c["id"],"concept":concept,"condition":c["condition"],"anchors":{"cue":[t]}})
            for m in OWNERS:
                selected[m,site,concept,"cue"].add(feature)
            edit = {"node":n,"active":active,"states":states,"output":None,"controls":[]}
            if active:
                edit["output"] = output_probe(exp,c["view"],[n],g,c)
                edit["controls"] = [{"node":x,"output":output_probe(exp,c["view"],[x],g,c)}
                                    for x in matched_controls(exp,n,g,firing)]
        duration = None
        if c["family"] in {"liquidity","time_horizon"}:
            ts = [i for span in c["spans"] if span["concept"]=="risk_or_constraint"
                    for i in span["positions"] if c["tokens"][i].strip() in {"days","months"}]
            t, = ts
            a,b = ((*pair,t) for pair in DURATION)
            duration = {"edge":[a,b],"active":all(bool(g[exp.sites[s]["bank"]][t,i]) for s,i in DURATION)}
            if duration["active"]:
                raw,order = ranked_parents(exp,b,ids,allowed,g,exp.coefficient_rows(g,v))
                duration["signed"] = {m:{"E":raw[m].get(a,0.),
                                          "rank":order[m].index(a)+1 if a in order[m] else None}
                                      for m in OWNERS}
                duration["exact_total_dependency"] = exact_edge({"from":a,"to":b},exp.models,ids,v,g,
                                                                 exp.sites,exp.factors,exp.device)
                duration["output"] = output_probe(exp,c["view"],[a],g,c)
        atomic_json(out/f'{c["id"]}.json',{"case":c["id"],"baseline":baseline,"edit":edit,"duration":duration})
        done.append(c["id"])
    if unchanged(exp.models,RUN)!=p["expected_native_hashes"]:
        raise ValueError("Native weights changed during evaluation")
    probes = list(confirmation_probes(groups,readings,selected))
    atomic_json(out/"complete.json",{"job":job,"packet_sha256":digest(packet_path),"snapshot":SNAPSHOT,
                                     "native_hashes":p["expected_native_hashes"],"cases":done,"eq27":probes})


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for x in ("packet","authorization","out"):
        p.add_argument(x,type=Path)
    args=p.parse_args()
    run(args.packet,args.authorization,args.out)
