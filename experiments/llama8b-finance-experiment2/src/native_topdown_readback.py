"""Check native Phase A completeness, exact scores, and paired-seed receipts."""

import argparse
import math
from pathlib import Path

from authentic_advice_readback import check_response
from authentic_followup_packet import MEASURED_SHA, OWNERS, write_new
from freeze_tasks import digest, read
from native_topdown_packet import FOLLOWUP_SHA, MODES
from run_native_topdown import archive_baselines, condition_seeds


def check_fixed(case, fixed):
    if set(fixed) != {"advice","fact"}:
        raise ValueError("Advisory and fact scores are both required")
    for key, plan in (("advice",case["advice"]),("fact",case["fact"]["fixed"])):
        if set(fixed[key]) != {p["name"] for p in plan}:
            raise ValueError("Unexpected continuation score identities")
        for f in plan:
            for (ids, cut),(total, mean) in zip(f["pair"],fixed[key][f["name"]],strict=True):
                if (not math.isfinite(total) or not math.isfinite(mean) or total > 0
                        or not math.isclose(total/(len(ids)-cut),mean,abs_tol=1e-5,rel_tol=1e-6)):
                    raise ValueError("Native fixed-continuation score is inconsistent")


def readback(packet_path, advice_path, followup_path, run):
    p, old, causal = (read(x) for x in (packet_path,advice_path,followup_path))
    start, end = read(run/"start.json"), read(run/"complete.json")
    phase = start["phase"]
    identity = {"job":start["job"],"phase":phase,"snapshot":p["snapshot"],
                "packet_sha256":digest(packet_path),"source_manifest_sha256":start["source_manifest_sha256"],
                "advice_sha256":MEASURED_SHA,"followup_sha256":FOLLOWUP_SHA,"native_hashes":p["expected_native_hashes"]}
    if (any(x.get(k)!=v for x in (start,end) for k,v in identity.items())
            or digest(advice_path)!=MEASURED_SHA or digest(followup_path)!=FOLLOWUP_SHA
            or end["status"] not in {"NATIVE_PHASE_COMPLETE","BUDGET_STOP_PARTIAL"}
            or end["inventory_sha256"]!=digest(run/"parameter_inventory.json")):
        raise ValueError("Native phase receipt does not bind the frozen evidence")
    finished = {tuple(row) for row in end["completed"]}
    if len(finished)!=len(end["completed"]):
        raise ValueError("Duplicate completed native conditions")
    coverage, rows, expected = {}, {}, set()
    limit = p["generation"]["max_ood_new_tokens"]
    for c in p["cases"]:
        k=c["id"]
        base=run/"baseline"/f"{k}.json"
        task_result={"baseline":None,"conditions":{}}
        cv={"baseline":False,"conditions":{}}
        expected.add((k,"baseline","clean"))
        if base.exists():
            baseline=read(base)
            if (baseline["case"]!=k or baseline["archived"]!=archive_baselines(
                    old,causal,{**c,"generation_limit":limit},p["seeds"])
                    or set(baseline["fixed"])!=set(OWNERS) or (k,"baseline","clean") not in finished):
                raise ValueError("Baseline must match the unchanged archived generation")
            for f in baseline["fixed"].values():
                check_fixed(c,f)
            task_result["baseline"]=baseline
            cv["baseline"]=True
        elif (k,"baseline","clean") in finished:
            raise ValueError("Missing completed baseline")
        for scope in p["scopes"][phase]:
            for mode in MODES:
                name=scope["id"]
                expected.add((k,name,mode))
                path=run/"conditions"/f"{k}--{name}--{mode}.json"
                label=f"{name}:{mode}"
                cv["conditions"][label]="UNMEASURED"
                if not path.exists():
                    if (k,name,mode) in finished:
                        raise ValueError("Missing completed condition")
                    continue
                row=read(path)
                if (not cv["baseline"] or (row["case"],row["scope"],row["mode"])!=(k,name,mode)
                        or row["status"] not in {"COMPLETE","FIXED_SCORED"}
                        or ((k,name,mode) in finished)!=(row["status"]=="COMPLETE")):
                    raise ValueError("Native condition mixed scopes or lacks its baseline")
                check_fixed(c,row["fixed"])
                seeds=condition_seeds(c,scope,p)
                n=len(row["samples"])
                if ([x["seed"] for x in row["samples"]]!=seeds[:n]
                        or (row["status"]=="COMPLETE" and n!=len(seeds))):
                    raise ValueError("Missing or misaligned paired seeds")
                for sample in row["samples"]:
                    check_response({"id":k,"base":c},sample["response"],limit)
                cv["conditions"][label]=row["status"]
                task_result["conditions"][label]=row
        rows[k]=task_result
        coverage[k]=cv
    if (not finished<=expected or (end["status"]=="NATIVE_PHASE_COMPLETE" and finished!=expected)):
        raise ValueError("Native terminal coverage does not match the case roster")
    return {**identity,"status":end["status"],"terminal_sha256":digest(run/"complete.json"),
            "scope_spec":p["scopes"][phase],"coverage":coverage,
            "inventory":read(run/"parameter_inventory.json"),"rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("packet","advice","followup","run","output"):
        parser.add_argument(field,type=Path)
    a=parser.parse_args()
    write_new(a.output,readback(a.packet,a.advice,a.followup,a.run))
