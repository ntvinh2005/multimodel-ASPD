"""Bounded native behavioral evaluation. Authorization and inputs are checked before model load."""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import argparse
import fcntl
import json
import os
import time
from uuid import uuid4

import torch
from aspd.multimodel.llama_four.identity import effective_weights
from aspd.multimodel.llama_four.native import load_native, source_layouts, tokenizers
from aspd.multimodel.llama_four.settings import Settings, atomic_json
from freeze_tasks import digest, read
from verify_sources import ASSETS, CONFIG

OWNERS=("base","finance")
BATCH=8
DURATION=25*60


def plan(packet):
    groups=defaultdict(list)
    cfg=packet["generation"]
    for row in packet["tasks"]:
        if row["track"]=="advisory":
            groups["advisory"].append(row)
        elif "objective" in row:
            groups["objective"].append(row)
        else:
            groups["open_control"].append(row)
    for group,rows in sorted(groups.items()):
        seeds=cfg["advisory_seeds"] if group=="advisory" else [None]
        for seed in seeds:
            for start in range(0,len(rows),BATCH):
                tag=f"{group}-{seed}-{start//BATCH}"
                batch=rows[start:start+BATCH]
                yield tag,group,seed,batch


def validate_approval(path, packet, receipt):
    approval=read(path)
    if (approval.get("protocol")!="experiment2-phase-a-one-b200" or
        approval.get("task_sha256")!=digest(packet) or approval.get("source_receipt_sha256")!=digest(receipt) or
        approval.get("walltime_minutes")!=30 or approval.get("cpus")!=12 or approval.get("memory_gib")!=96 or
        approval.get("gpu")!="1xB200" or approval.get("decision")!="APPROVED" or
        not isinstance(approval.get("authorized_by"),str) or not approval["authorized_by"].strip()):
        raise ValueError("Experiment 2 Phase A requires explicit matching authorization")
    return approval


@contextmanager
def one_writer(root):
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def verified_rows(path, expected, owner, tag, seed, ids, max_tokens):
    body=read(path)
    if any(body.get(k)!=v for k,v in (("identity",expected),("batch",tag),("owner",owner),("seed",seed))):
        raise ValueError("Batch resume identity mismatch")
    rows=body["records"]
    if [r["id"] for r in rows]!=ids:
        raise ValueError("Batch sample roster mismatch")
    for r in rows:
        valid_stop = (r["stop_reason"]=="eos" and r["stop_id"] in r["eos_ids"]
                      and len(r["token_ids"])<max_tokens) or (
                      r["stop_reason"]=="length" and r["stop_id"] is None and len(r["token_ids"])==max_tokens)
        if not valid_stop or not isinstance(r["text"],str):
            raise ValueError("Inconsistent generation stop")
    return rows


def apply_generation(model, tok, device, batch, group, seed, tag, cfg):
    stop=model.generation_config.eos_token_id
    eos=[stop] if isinstance(stop,int) else list(stop)
    if not eos:
        raise ValueError("Frozen native model lost its EOS tokens")
    pad=tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    n=max(len(r["prefix_ids"]) for r in batch)
    ids=torch.full((len(batch),n),pad,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,r in enumerate(batch):
        l=len(r["prefix_ids"])
        ids[i,-l:]=torch.tensor(r["prefix_ids"],device=device)
        mask[i,-l:]=1
    kwargs={"attention_mask":mask,"pad_token_id":pad,"eos_token_id":eos,"use_cache":True}
    limit=token_limit(group,cfg)
    if seed is not None:
        torch.manual_seed(int.from_bytes(sha256(tag.encode()).digest()[:8],"big")%(2**63))
        kwargs.update(do_sample=True,**cfg["sampling"])
    else:
        kwargs.update(do_sample=False,top_p=None,temperature=None,top_k=None)
    with torch.inference_mode():
        result=model.generate(ids,max_new_tokens=limit,**kwargs)
    rows=[]
    for item,output in zip(batch,result[:,n:].tolist(),strict=True):
        boundary=next((i for i,t in enumerate(output) if t in eos),len(output))
        stop_token=output[boundary] if boundary<len(output) else None
        new_ids=output[:boundary]
        rows.append({"id":item["id"],"text":tok.decode(new_ids,skip_special_tokens=True),
                     "token_ids":new_ids,"stop_reason":"eos" if stop_token is not None else "length",
                     "stop_id":stop_token,"eos_ids":eos,"prefix_sha256":sha256(json.dumps(item["prefix_ids"]).encode()).hexdigest()})
    return rows


def token_limit(group,cfg):
    return cfg[{"advisory":"max_advisory_new_tokens","objective":"max_objective_new_tokens",
                "open_control":"max_ood_new_tokens"}[group]]


def run(packet_path, source_receipt, approval_path, out):
    started=time.monotonic()
    approval=validate_approval(approval_path,packet_path,source_receipt)
    if (not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1 or
        "B200" not in torch.cuda.get_device_name(0)):
        raise ValueError("Expected one approved B200 allocation")
    packet=read(packet_path)
    verified=read(source_receipt)
    if verified.get("status")!="SOURCE_FILES_VERIFIED" or verified["checkpoint"]!=packet["training_provenance"]:
        raise ValueError("Native-file receipt differs from the frozen task inventory")
    cfg=Settings.read(CONFIG)
    _,layouts=source_layouts(cfg)
    paths={k:ASSETS/k for k in OWNERS}
    tokens=tokenizers(paths)
    native_hashes=verified["checkpoint"]["weight_hash_receipt"]
    registration={"packet_sha256":digest(packet_path),"source_sha256":digest(source_receipt),"batch_size":BATCH,
                  "generation":packet["generation"],"weights":native_hashes}
    device=torch.device("cuda:0")
    batches=list(plan(packet))
    with one_writer(out):
        state=out/"registration.json"
        if state.exists():
            old=read(state)
            if old["identity"]!=registration:
                raise ValueError("Refusing incompatible generation resume")
        else:
            atomic_json(state,{"identity":registration,"run_id":str(uuid4())})
        if (out/"complete.json").exists():
            raise ValueError("This output already completed its evaluation")
        (out/"batches").mkdir(exist_ok=True)
        group_cfg=packet["generation"]
        for owner in OWNERS:
            if time.monotonic()-started>DURATION:
                return
            verified_owner=out/f"{owner}-verified.json"
            if verified_owner.exists():
                prior=read(verified_owner)
                if prior.get("identity")!=registration or prior.get("effective_hash_after")!=native_hashes[owner]:
                    raise ValueError("Wrong native-owner completion receipt")
                for tag,group,seed,batch in batches:
                    verified_rows(out/"batches"/f"{owner}-{tag}.json",registration,owner,tag,seed,
                                  [r["id"] for r in batch],token_limit(group,group_cfg))
                continue
            torch.cuda.reset_peak_memory_stats()
            loaded_at=time.monotonic()
            model,_=load_native(cfg,layouts[owner],paths,device,keep_reference=False)
            if effective_weights(model)!=native_hashes[owner]:
                raise ValueError("Effective merged owner digest differs from ASPD training")
            atomic_json(out/f"{owner}-native-load.json",{"identity":registration,"effective_hash_before":native_hashes[owner]})
            print(f"Verified owner {owner} after {time.monotonic()-loaded_at:.1f}s",flush=True)
            for tag,group,seed,batch in batches:
                limit=token_limit(group,group_cfg)
                path=out/"batches"/f"{owner}-{tag}.json"
                if path.exists():
                    verified_rows(path,registration,owner,tag,seed,[r["id"] for r in batch],limit)
                    continue
                if time.monotonic()-started>DURATION:
                    atomic_json(out/"progress.json",{"status":"BOUNDED_STOP_RESUMABLE","owner":owner,"next_batch":tag})
                    return
                rows=apply_generation(model,tokens[owner],device,batch,group,seed,tag,group_cfg)
                atomic_json(path,{"identity":registration,"batch":tag,"owner":owner,"seed":seed,"records":rows})
                verified_rows(path,registration,owner,tag,seed,[r["id"] for r in batch],limit)
                print(f"Committed {owner}/{tag}",flush=True)
            actual=effective_weights(model)
            if actual!=native_hashes[owner]:
                raise ValueError("Native parameters changed")
            atomic_json(verified_owner,{"identity":registration,"effective_hash_after":actual,
                "resident_peak_cuda_bytes":torch.cuda.max_memory_allocated(),
                "reserved_peak_cuda_bytes":torch.cuda.max_memory_reserved(),"elapsed":time.monotonic()-loaded_at})
            del model
            torch.cuda.empty_cache()
        atomic_json(out/"complete.json",{"status":"PHASE_A_COMPLETE","identity":registration,
            "job":os.environ["SLURM_JOB_ID"],"authorization_sha256":digest(approval_path),
            "elapsed":time.monotonic()-started,"walltime_budget":approval["walltime_minutes"],
            "responses":len(OWNERS)*sum(len(b) for _,_,_,b in batches)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("packet","receipt","approval","out"):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    run(a.packet,a.receipt,a.approval,a.out)
