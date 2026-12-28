"""Verify the approved factual confirmation and make a Workbench receipt."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from factual_confirmation import classify
from freeze_tasks import digest, read
from run_factual_confirmation import DURATION, OWNERS, confirmation_probes
from verify_trace import verify_output


def pair_scores(case, values, owner):
    a = values[owner]
    fixed = case["fixed"][0]["pair"]
    for (ids,cut),(total,mean) in zip(fixed,a,strict=True):
        if not all(math.isfinite(x) for x in (total,mean)) or not math.isclose(
            mean,total/(len(ids)-cut),rel_tol=1e-6,abs_tol=1e-7
        ):
            raise ValueError(f"Bad continuation score on {case['id']}/{owner}")
    k = case["expected_index"]
    return ["correct" if a[k][i]>a[1-k][i] else "incorrect" if a[k][i]<a[1-k][i] else "tie"
            for i in (0,1)]


def readback(packet_path, run, job):
    p,head,end = read(packet_path),read(run/"start.json"),read(run/"complete.json")
    sig = digest(packet_path)
    ids = [c["id"] for c in p["tasks"]]
    if not (head["job"]==end["job"]==str(job) and head["packet_sha256"]==end["packet_sha256"]==sig and
            head["parity"]["status"]=="PASS" and end["snapshot"]==p["snapshot"] and
            end["native_hashes"]==p["expected_native_hashes"] and end["cases"]==ids and
            len(ids)==len(set(ids))==64):
        raise ValueError("Final factual confirmation identity or coverage does not match")
    native = read(run/"native.json")
    if set(native)!=set(ids):
        raise ValueError("Incomplete native response archive")
    candidates = {x["family"]:x for x in p["candidates"]}
    summary = defaultdict(Counter)
    rows, groups, readings, selected = {},[],{},defaultdict(set)
    for c in p["tasks"]:
        row = read(run/f'{c["id"]}.json')
        n = native[c["id"]]
        if row["case"]!=c["id"] or set(n)!=set(OWNERS) or set(row["baseline"])!=set(OWNERS):
            raise ValueError("Response or score receipt is misbound")
        row["native"] = n
        key = "max_objective_new_tokens" if c["stage"]=="comprehension" else "max_ood_new_tokens"
        length = p["generation"][key]
        for m,r in n.items():
            valid_stop = (r["stop_reason"]=="eos" and len(r["token_ids"])<length and r["stop_id"] in r["eos_ids"]
                          or r["stop_reason"]=="length" and len(r["token_ids"])==length and r["stop_id"] is None)
            if (not valid_stop or r["id"]!=c["id"] or r["classification"]!=classify(c,r) or
                r["prefix_sha256"]!=sha256(json.dumps(c["prefix_ids"]).encode()).hexdigest()):
                raise ValueError(f"Native response does not match {c['id']}/{m}")
            total,mean = pair_scores(c,row["baseline"],m)
            row.setdefault("fixed_classification",{})[m] = {"sum":total,"mean":mean}
            summary[c["family"],m,c["stage"]].update(
                [("native",r["classification"]),("sum",total),("mean",mean)])
        spec = candidates[c["family"]]
        t = c.get("protected_token") if spec["named_anchor"]=="protected_option" else c["cue_token"]
        edit = row["edit"]
        if (edit is None)!=(t is None):
            raise ValueError("Unexpected candidate anchor coverage")
        if edit is not None:
            site,feature = spec["operator"]
            if edit["node"]!=[site,feature,t]:
                raise ValueError("Edited occurrence changed from the frozen probe")
            active = edit["active"]
            if active:
                if (set(edit["states"])!=set(OWNERS) or set(edit["output"])!=set(OWNERS) or
                    not all(math.isfinite(edit["states"][m]["e"]) for m in OWNERS)):
                    raise ValueError("Active occurrence lacks valid states or exact output")
                verify_output(edit["output"])
                for ctl in edit["controls"]:
                    verify_output(ctl["output"])
            elif edit["states"] or edit["output"] is not None or edit["controls"]:
                raise ValueError("Inactive gate cannot have an ablation result")
            readings[c["id"]] = {m:{site:{t:{feature:(edit["states"][m]["e"],None)} if active else {}}} for m in OWNERS}
            key = f'{c["family"]}:{c["stage"]}'
            groups.append({"id":c["id"],"concept":key,"condition":c["condition"],"anchors":{"cue":[t]}})
            for m in OWNERS:
                selected[m,site,key,"cue"].add(feature)
        duration = row["duration"]
        if (duration is not None)!=(c["family"] in {"liquidity","time_horizon"}):
            raise ValueError("Unexpected duration-edge coverage")
        if duration is not None:
            pt, = [i for s in c["spans"] if s["concept"]=="risk_or_constraint"
                   for i in s["positions"] if c["tokens"][i].strip() in {"days","months"}]
            if duration["edge"]!=[[*pair,pt] for pair in DURATION]:
                raise ValueError("Duration-edge occurrence changed")
            if duration["active"]:
                verify_output(duration["output"])
                for m in OWNERS:
                    if not math.isfinite(duration["exact_total_dependency"][m]["exact_e_difference"]):
                        raise ValueError("Nonfinite exact effect on duration edge")
        rows[c["id"]] = row
    probes = list(confirmation_probes(groups,readings,selected))
    if probes!=end["eq27"]:
        raise ValueError("Equation 27 or inactive occurrences changed on readback")
    table = [{"family":f,"owner":m,"stage":s,
              "counts":{basis:{k:n for (b,k),n in c.items() if b==basis} for basis in ("native","sum","mean")}}
             for (f,m,s),c in sorted(summary.items())]
    pairs = []
    for c in p["tasks"]:
        if c["stage"] != "comprehension":
            continue
        r = c["id"].removesuffix("comprehension")+"recommendation"
        for m in OWNERS:
            pairs.append({"family":c["family"],"pair":c["pair"],"arm":c["arm"],"owner":m,
                          "factual":c["id"],"recommendation":r,
                          "native":[rows[k]["native"][m]["classification"] for k in (c["id"],r)],
                          "fixed":[rows[k]["fixed_classification"][m] for k in (c["id"],r)]})
    return {"job":str(job),"status":"TERMINAL","packet_sha256":sig,"source_job":p["source_job"],
            "terminal_sha256":digest(run/"complete.json"),"rows":rows,"table":table,
            "equation27":probes,"scenario_pairs":pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("job",type=int)
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    atomic_json(a.output,readback(a.packet,a.run,a.job))
