"""Run native responses and existing fixed-continuation scores, without circuit tracing."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import time

from behavioral_controls import OWNERS, PROTOCOL, classify, paired_summary
from freeze_tasks import digest, read


def authorize(packet_path, approval_path):
    packet,approval = read(packet_path),read(approval_path)
    if (packet["status"]!="FROZEN_UNMEASURED" or packet["protocol"]!=PROTOCOL or not approval.get("authorized_by")
        or any(approval.get(k)!=v for k,v in {
            "packet_sha256":digest(packet_path),"protocol":PROTOCOL,"decision":"APPROVED",
            "gpu_type":"B200","gpus":1,"cpus":12,"memory_gib":96,"walltime_minutes":30}.items())):
        raise ValueError("A fresh authorization bound to the controls packet is required")
    return packet


def evaluate_batch(exp, batch, cfg):
    from focused_replay import evaluate
    from phase_a import apply_generation

    group = "open_control" if batch[0]["assay"]=="recommendation" else "objective"
    result = {c["id"]:{} for c in batch}
    for m in OWNERS:
        model = exp.models[m]
        native = apply_generation(model,exp.tokens,exp.device,batch,group,None,batch[0]["assay"],cfg)
        for c,r in zip(batch,native,strict=True):
            fixed = evaluate(model,c["fixed"][0]["pair"],exp.device) if "fixed" in c else None
            result[c["id"]][m] = {"native":r,"answer":classify(c,r),"fixed":fixed}
    return result


def verify_cases(packet, cases):
    tasks = {c["id"]:c for c in packet["tasks"]}
    if set(tasks)!=set(cases) or len(tasks)!=112:
        raise ValueError("Incomplete balanced controls")
    for i,c in tasks.items():
        if set(cases[i])!=set(OWNERS):
            raise ValueError("Incomplete model pairing")
        cap_key = "max_ood_new_tokens" if c["assay"]=="recommendation" else "max_objective_new_tokens"
        cap = packet["generation"][cap_key]
        for r in cases[i].values():
            n = r["native"]
            stop_ok = (n["stop_reason"]=="eos" and n["stop_id"] in n["eos_ids"] and len(n["token_ids"])<cap or
                       n["stop_reason"]=="length" and n["stop_id"] is None and len(n["token_ids"])==cap)
            if (n["id"]!=i or n["prefix_sha256"]!=sha256(json.dumps(c["prefix_ids"]).encode()).hexdigest()
                or not stop_ok or classify(c,n)!=r["answer"]):
                raise ValueError(f"Native response identity, stop or answer changed: {i}")
            if c["assay"]=="open":
                if r["fixed"] is not None:
                    raise ValueError("Open questions must have no fixed alternatives")
                continue
            for (total,mean),size in zip(r["fixed"],c["continuation_lengths"],strict=True):
                if not math.isfinite(total) or not math.isfinite(mean) or not math.isclose(
                    total/size,mean,rel_tol=1e-6,abs_tol=1e-7):
                    raise ValueError(f"Malformed continuation score: {i}")


def run(packet_path, approval_path, out):
    p = authorize(packet_path,approval_path)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("Expected a bounded Slurm allocation")
    import torch
    if torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one B200")
    from aspd.multimodel.llama_four.settings import atomic_json
    from audit_task import RUN, SNAPSHOT
    from gpu_task import Experiment
    from phase1 import native_parity
    from semantic_eval import unchanged

    if SNAPSHOT!=p["snapshot"]:
        raise ValueError("Checkpoint changed")
    end = time.monotonic()+25*60
    out.mkdir(mode=0o700)
    exp = Experiment(SimpleNamespace())
    parity = native_parity(exp)
    tok = sha256(exp.tokens.backend_tokenizer.to_str().encode()).hexdigest()
    if (parity["status"]!="PASS" or unchanged(exp.models,RUN)!=p["expected_native_hashes"] or
        set(p["tokenizer_fingerprints"].values())!={tok}):
        raise ValueError("Native provenance changed")
    identity = {"job":job,"packet_sha256":digest(packet_path),"snapshot":SNAPSHOT}
    atomic_json(out/"start.json",{**identity,"parity":parity})
    cases = {}
    for assay in ("recommendation","polarity","open"):
        subset = [c for c in p["tasks"] if c["assay"]==assay]
        for start in range(0,len(subset),4):
            if time.monotonic()>=end:
                raise TimeoutError("Working deadline reached; completed batches are preserved")
            batch=evaluate_batch(exp,subset[start:start+4],p["generation"])
            atomic_json(out/f"{assay}-{start:03d}.json",batch)
            cases.update(batch)
    verify_cases(p,cases)
    hashes = unchanged(exp.models,RUN)
    if hashes!=p["expected_native_hashes"]:
        raise ValueError("Native weights changed during the evaluation")
    atomic_json(out/"complete.json",{**identity,"native_hashes":hashes,"results":cases,
                                     "comparisons":paired_summary(p["tasks"],cases)})


def readback(packet_path, directory, job):
    p, start, end = read(packet_path), read(directory/"start.json"), read(directory/"complete.json")
    sig = digest(packet_path)
    if not (start["job"]==end["job"]==str(job) and start["packet_sha256"]==end["packet_sha256"]==sig and
            start["snapshot"]==end["snapshot"]==p["snapshot"] and start["parity"]["status"]=="PASS" and
            end["native_hashes"]==p["expected_native_hashes"]):
        raise ValueError("Terminal controls identity changed")
    results = {}
    for assay in ("recommendation","polarity","open"):
        ids = [x["id"] for x in p["tasks"] if x["assay"]==assay]
        for i in range(0,len(ids),4):
            batch = read(directory/f"{assay}-{i:03d}.json")
            if set(batch)!=set(ids[i:i+4]):
                raise ValueError("Persisted batch membership differs from the manifest")
            results.update(batch)
    verify_cases(p,results)
    comparisons = paired_summary(p["tasks"],results)
    if end["results"]!=results or end["comparisons"]!=comparisons:
        raise ValueError("Saved behavior is inconsistent with the independent readback")
    return {**end,"status":"TERMINAL_BEHAVIOR","terminal_sha256":digest(directory/"complete.json")}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="mode",required=True)
    launch=subs.add_parser("run")
    for name in ("packet","approval","output"):
        launch.add_argument(name,type=Path)
    check=subs.add_parser("readback")
    check.add_argument("packet",type=Path)
    check.add_argument("run",type=Path)
    check.add_argument("job",type=int)
    check.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.mode=="run":
        run(args.packet,args.approval,args.output)
    else:
        result=readback(args.packet,args.run,args.job)
        with args.output.open("x",encoding="utf-8") as stream:
            json.dump(result,stream,indent=2)
            stream.write("\n")
