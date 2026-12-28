"""One bounded continuation: objective risk traces and paired native cap replay."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import time

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from audit_task import RUN
from freeze_tasks import PKG, digest, read
from gpu_task import Experiment
from objective_sensitivity import extract
from operator_scan import counts
from phase1 import native_parity
from phase_a import OWNERS, apply_generation, plan
from review import corpus
from semantic_eval import unchanged
from trace_experiment1 import trace

LIMIT=1024
PRIORITY=("01","06","07","10","04","02","05","11","12","08","09","03")
CUES={
    "01":("loses 10 credits","1-in-10 chance","gains 2","eliminate the loss risk"),
    "02":("identical average returns","wider variation"),
    "03":("perfectly positively correlated","common price shock"),
    "04":("default chance is uncertain","very little data"),
    "05":("bounded above","90 credits"),
    "06":("10% asset drop","two-times gross levered position","fixed debt","initial equity"),
    "07":("greater chance of a loss","probability 35%","probability 5%","greater maximum loss"),
    "08":("lose 70 credits at most","lose 30 credits at most","maximum loss"),
    "09":("locked account before a bill","immediate risk"),
    "10":("guaranteed 2% nominal return","uncertain inflation","real return"),
    "11":("past four years","Without further assumptions","fifth gain guaranteed"),
    "12":("repayment only if a specified event happens","before the event"),
}


def paired_rows(rows):
    result=defaultdict(dict)
    for row in rows:
        k=row["task"]["id"],row["seed"]
        if row["owner"] in result[k]:
            raise ValueError("Duplicated owner in native receipt")
        result[k][row["owner"]]=row
    if any(set(r)!=set(OWNERS) for r in result.values()):
        raise ValueError("Incomplete native pairs")
    return result


def replay_keys(rows, packet):
    paired=paired_rows(rows)
    affected={k for k,v in paired.items()
              if v["base"]["task"]["track"]=="advisory" and
              any(x["response"]["stop_reason"]=="length" for x in v.values())}
    roster=[(tag,group,seed,batch) for tag,group,seed,batch in plan(packet)
            if group=="advisory" and any((r["id"],seed) in affected for r in batch)]
    if not affected:
        raise ValueError("No cap-affected advisory pairs to replay")
    return paired,affected,roster


def semantic_spans(tok,task,suffix):
    msg=[{"role":"user","content":task["prompt"]}]
    rendered=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
    if enc["input_ids"]!=task["prefix_ids"]:
        raise ValueError("Frozen model prompt changed")
    qspan=task["annotations"][0]
    question=qspan["text"]
    pos0=rendered.index(task["prompt"])+qspan["character_range_in_user_message"][0]
    spans=[]
    for cue in CUES[suffix]:
        if question.count(cue)!=1:
            raise ValueError(f"Ambiguous risk cue {cue!r}")
        a=pos0+question.index(cue); b=a+len(cue)
        pos=[t for t,(lo,hi) in enumerate(enc["offset_mapping"]) if hi>a and lo<b]
        if not pos or not set(pos)<=set(qspan["positions"]):
            raise ValueError("Risk cue escapes the frozen question span")
        spans.append({"concept":"risk cue","text":cue,"positions":pos})
    return spans


def risk_specs(tok,rows):
    p=paired_rows(rows)
    items=[]
    for suffix in PRIORITY:
        id_=f"capability-risk_comprehension-{suffix}"
        pair=p[id_,None]
        task=pair["base"]["task"]
        observed={m:extract(pair[m]["response"]["text"])[0] for m in OWNERS}
        want=task["objective"]["answer"]
        if any(x is None for x in observed.values()):
            raise ValueError("Risk trace must use explicit observed choices")
        wrong=observed["finance"]
        kind="base_correct_finance_wrong" if observed["base"]==want and wrong!=want else (
             "both_correct_control" if all(c==want for c in observed.values()) else "both_wrong_control")
        # For a both-correct control the foil is a fixed alternative from the original choices,
        # chosen independently of interventions. For discordant cases it is the observed Finance choice.
        foil=wrong if wrong!=want else next(c for c in "ABCD" if c!=want)
        labels=[]
        for c in (foil,want):
            ts=tok.encode(c,add_special_tokens=False)
            if len(ts)!=1:
                raise ValueError("Expected one native option token")
            labels.append(ts[0])
        ids=task["prefix_ids"]
        views=[{"name":"pre_choice_token","scope":"prefix","ids":ids,"labels":labels},
               {"name":"prompt","scope":"prompt","ids":ids,"labels":labels}]
        items.append({"id":id_,"kind":kind,"family":task["family"],"split":task["split"],
                      "task":task,"observed":observed,"native_visible":{m:pair[m]["response"] for m in OWNERS},
                      "foil":foil,"correct":want,"prefix_ids":ids,"spans":semantic_spans(tok,task,suffix),
                      "fixed":[{"name":"foil option vs correct option","pair":[[ids+[c],len(ids)] for c in labels]}],
                      "views":views})
    return items


def check_authorization(path,packet_path,phase):
    a=read(path)
    if (a.get("protocol")!="experiment2-cap-replay-and-risk-one-b200" or
        a.get("decision")!="APPROVED" or not a.get("authorized_by") or
        a.get("packet_sha256")!=digest(packet_path) or a.get("phase_a_receipt_sha256")!=digest(phase/"complete.json") or
        a.get("generation_cap")!=LIMIT or a.get("walltime_minutes")!=30):
        raise ValueError("Missing authorization for the exact bounded continuation inputs")


def replay_equal_prefix(old,new):
    n=len(old["token_ids"])
    return (new["token_ids"][:n]==old["token_ids"] and
            (old["stop_reason"]=="length" or
             (new["token_ids"]==old["token_ids"] and new["stop_id"]==old["stop_id"])))


def run(args):
    started=time.monotonic()
    check_authorization(args.approval,args.packet,args.phase_a)
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one approved B200 allocation")
    packet=read(args.packet)
    rows=corpus(args.packet,args.phase_a)
    paired,affected,roster=replay_keys(rows,packet)
    args.out.mkdir(mode=0o700)
    batches=args.out/"advisory";batches.mkdir()
    risk=args.out/"risk";risk.mkdir()
    exp=Experiment(SimpleNamespace())
    atomic_json(args.out/"parity.json",native_parity(exp))
    specs=risk_specs(exp.tokens,rows)
    atomic_json(risk/"cases.json",specs)
    identity={"job":os.environ["SLURM_JOB_ID"],"task_sha256":digest(args.packet),
              "phase_a_sha256":digest(args.phase_a/"complete.json"),"weights":unchanged(exp.models,RUN),
              "baseline_cap":packet["generation"]["max_advisory_new_tokens"],"cap":LIMIT,
              "batch_count":len(roster),"affected_pairs":len(affected)}
    atomic_json(args.out/"identity.json",identity)
    end=started+25*60
    initial=started+8*60
    firing={b:counts(read(RUN/"run/milestones/sparse-12208.json"),b).tolist() for b in ("pre","mid")}
    failures=[]
    finished=[]

    def inspect(task,view,deadline):
        file=risk/f'{task["id"]}-{view["name"]}.json'
        if time.monotonic()>deadline:
            return
        def save(q):
            atomic_json(file,{"task":task["id"],"contrast":task["kind"],"view":q})
        try:
            result=trace(exp,task,view,firing,deadline,save)
            save(result)
            finished.append({"task":task["id"],"scope":view["name"],"status":result["completion"]})
            print(f"Risk {task['id']} {view['name']}: {result['completion']} ({len(result['edges'])} edges)",flush=True)
        except (ValueError,RuntimeError) as error:
            failures.append({"task":task["id"],"scope":view["name"],"error":str(error)})
            atomic_json(risk/"errors.json",failures)
            if isinstance(error,torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            print(f"Risk scope failed: {task['id']} {error}",flush=True)

    for task in specs[:3]:
        inspect(task,task["views"][0],initial)
    cfg={**packet["generation"],"max_advisory_new_tokens":LIMIT}
    complete=[]
    for tag,group,seed,batch in roster:
        if time.monotonic()>end:
            break
        measures={}
        for m in OWNERS:
            records=apply_generation(exp.models[m],exp.tokens,exp.device,batch,group,seed,tag,cfg)
            for q in records:
                old=paired[q["id"],seed][m]["response"]
                if q["prefix_sha256"]!=old["prefix_sha256"] or q["eos_ids"]!=old["eos_ids"]:
                    raise ValueError("Advisory replay changed prompt or EOS")
                q["original_stop_reason"]=old["stop_reason"]
                q["same_saved_prefix"]=replay_equal_prefix(old,q)
                q["affected_original_pair"]=(q["id"],seed) in affected
            measures[m]=records
        atomic_json(batches/f"{tag}.json",{"identity":identity,"batch":tag,"seed":seed,"records":measures})
        complete.append(tag)
        print(f"Advisory {len(complete)}/{len(roster)} {tag}",flush=True)
    for task in specs[3:]:
        inspect(task,task["views"][0],end)
    for task in specs:
        inspect(task,task["views"][1],end)
    atomic_json(args.out/"complete.json",{
        **identity,"native_hashes_after":unchanged(exp.models,RUN),"committed_advisory_batches":complete,
        "advisory_status":"COMPLETE" if len(complete)==len(roster) else "PARTIAL_BUDGET_STOP",
        "risk_scopes":finished,"risk_errors":failures,"elapsed_seconds":time.monotonic()-started,
        "pending":"No advisory discovery until independent blinded review."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","phase_a","approval","out"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
