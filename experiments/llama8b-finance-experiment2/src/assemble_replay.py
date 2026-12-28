"""Verify the capped replay and prepare a separate compatible blind review corpus."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import os
from zipfile import ZipFile, ZIP_DEFLATED

from aspd.multimodel.llama_four.native import tokenizers
from aspd.multimodel.llama_four.settings import atomic_json
from continue_finance import LIMIT, replay_equal_prefix, replay_keys
from freeze_tasks import PKG, digest, read
from phase_a import OWNERS, plan, token_limit, verified_rows
from review import corpus, masked_packets
from verify_sources import ASSETS


def verify_records(identity, tasks, models, original, affected, receipt, tag, seed, tok):
    if receipt["identity"]!=identity or receipt["batch"]!=tag or receipt["seed"]!=seed:
        raise ValueError(f"Replay identity mismatch for {tag}")
    for m in models:
        if [r["id"] for r in receipt["records"][m]]!=[x["id"] for x in tasks]:
            raise ValueError(f"Replay changed original batch roster for {m}:{tag}")
        for r in receipt["records"][m]:
            uid=r["id"]; old=original[uid,seed][m]["response"]
            valid_stop = (r["stop_reason"]=="eos" and r["stop_id"] in r["eos_ids"] and len(r["token_ids"])<LIMIT) or (
                          r["stop_reason"]=="length" and r["stop_id"] is None and len(r["token_ids"])==LIMIT)
            if (r["prefix_sha256"]!=old["prefix_sha256"] or r["eos_ids"]!=old["eos_ids"] or
                any(k in r["eos_ids"] for k in r["token_ids"]) or
                r["text"]!=tok[m].decode(r["token_ids"],skip_special_tokens=True) or not valid_stop or
                r["affected_original_pair"]!=((uid,seed) in affected) or r["original_stop_reason"]!=old["stop_reason"] or
                r["same_saved_prefix"]!=replay_equal_prefix(old,r)):
                raise ValueError(f"Replay response disagrees with pinned output provenance for {m}:{uid}:{seed}")


def summarize(original, affected, replay):
    outcomes=defaultdict(Counter)
    for tag,k in replay.items():
        seed=k["seed"]
        for m in OWNERS:
            for r in k["records"][m]:
                uid=r["id"]
                group=original[uid,seed][m]["task"]["family"]
                for f in (group,"all"):
                    x=outcomes[f,m]
                    x["verified_responses"]+=1
                    x["affected_pair_responses"]+=int((uid,seed) in affected)
                    x["old_length"]+=int(r["original_stop_reason"]=="length")
                    x["new_length"]+=int(r["stop_reason"]=="length")
                    x["affected_new_length"]+=int((uid,seed) in affected and r["stop_reason"]=="length")
                    x["original_prefix_equal"]+=int(r["same_saved_prefix"])
                    x["new_tokens"]+=len(r["token_ids"])
    return [{"family":f,"owner":m,**n} for (f,m),n in sorted(outcomes.items())]


def assemble(packet_path, phase_a, replay, dest):
    packet=read(packet_path)
    rows=corpus(packet_path,phase_a)
    orig,affected,roster=replay_keys(rows,packet)
    end=read(replay/"complete.json")
    identity=read(replay/"identity.json")
    verified=read(phase_a/"complete.json")
    if (end["advisory_status"]!="COMPLETE" or set(end["committed_advisory_batches"])!={x[0] for x in roster} or
        end["native_hashes_after"]!=identity["weights"] or identity["weights"]!=verified["identity"]["weights"] or
        identity["phase_a_sha256"]!=digest(phase_a/"complete.json") or identity["task_sha256"]!=digest(packet_path)
        or identity["cap"]!=LIMIT or identity["affected_pairs"]!=len(affected)):
        raise ValueError("Advisory replay is incomplete or no longer fits the frozen sources")
    tok=tokenizers({m:ASSETS/m for m in OWNERS})
    data={}
    for tag,_,seed,batch in roster:
        f=replay/"advisory"/f"{tag}.json"
        data[tag]=read(f)
        verify_records(identity,batch,OWNERS,orig,affected,data[tag],tag,seed,tok)
    dest.mkdir(mode=0o700)
    generation={**packet["generation"],"max_advisory_new_tokens":LIMIT}
    next_packet={**packet,"generation":generation}
    next_path=dest/"TASKS_REPLAY.json"
    atomic_json(next_path,next_packet)
    assembled=dest/"combined";assembled.mkdir(mode=0o700)
    (assembled/"batches").mkdir()
    combo={**verified["identity"],"packet_sha256":digest(next_path),"generation":generation}
    for tag,group,seed,batch in plan(next_packet):
        roster_ids=[x["id"] for x in batch]
        for m in OWNERS:
            if group=="advisory":
                rec=data[tag]["records"][m]
                job=identity["job"]
            else:
                p=phase_a/"batches"/f"{m}-{tag}.json"
                rec=verified_rows(p,verified["identity"],m,tag,seed,roster_ids,token_limit(group,packet["generation"]))
                job=verified["job"]
            atomic_json(assembled/"batches"/f"{m}-{tag}.json",{"identity":combo,"batch":tag,
                 "owner":m,"seed":seed,"records":rec,"source_job":job})
    for m in OWNERS:
        atomic_json(assembled/f"{m}-verified.json",{"identity":combo,"effective_hash_after":identity["weights"][m],
                    "kind":"COMPOSITE_VERIFIED_NATIVE_RESULTS","original_job":verified["job"],"advisory_job":identity["job"]})
    atomic_json(assembled/"complete.json",{"status":"PHASE_A_COMPLETE","identity":combo,"responses":len(rows),
                "kind":"COMPOSITE_VERIFIED_NATIVE_RESULTS","job":identity["job"],"source_jobs":{
                    "objective_and_open_control":verified["job"],"advisory":identity["job"]}})
    new_rows=corpus(next_path,assembled)
    masked=dest/"review"
    masked_packets(new_rows,masked,digest(assembled/"complete.json"))
    template=read(masked/"label_template.json")
    for z in template["labels"]:
        z.update(risk_fact_status=None,risk_fact_span=None)
    atomic_json(masked/"label_template.json",template)
    with ZipFile(masked/"BLINDED_REPLAY_REVIEW.zip","x",compression=ZIP_DEFLATED) as z:
        for filename in ("review_packet.json","label_template.json"):
            z.write(masked/filename,filename)
        for filename in ("REVIEW_RUBRIC.md","REPLAY_REVIEW_ADDENDUM.md"):
            z.write(PKG/filename,filename)
    with ZipFile(masked/"BLINDED_REPLAY_REVIEW.zip") as z:
        if z.testzip() or "private_key.json" in z.namelist():
            raise ValueError("Blinded review archive failed verification")
    atomic_json(dest/"REPLAY_SUMMARY.json",{"job":identity["job"],"original_job":verified["job"],
        "affected_original_pairs":len(affected),"replayed_paired_attempts":sum(len(k["records"]["base"]) for k in data.values()),
        "cap":LIMIT,"batch_count":len(roster),"family_counts":summarize(orig,affected,data),
        "replay_receipt_sha256":digest(replay/"complete.json"),"review_packet_sha256":digest(masked/"review_packet.json"),
        "zip_sha256":digest(masked/"BLINDED_REPLAY_REVIEW.zip"),
        "report_boundary":"Generated responses only. Two independent behavioral labels and adjudication remain required."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","phase_a","replay","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    assemble(a.packet,a.phase_a,a.replay,a.out)
