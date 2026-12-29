"""Verify final confirmation receipts and export the complete scalar evidence."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def text_digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def adjudications(path):
    if path is None:
        return {}
    return {(row["case"],row["model"],row["sha256"]):row["label"] for row in read(path)}


def verify_eq27(raw, module):
    expected={(target, split, axis, anchor, model) for target in module.TARGETS
              for split in ("discovery","held_out") for axis in module.AXES
              for anchor in module.ANCHORS for model in module.OWNERS}
    keys={(tuple(x["template"]),x["split"],x["axis"],x["anchor"],x["owner"]) for x in raw}
    if len(raw)!=len(expected) or keys!=expected:
        raise ValueError("Duplicate or missing Equation 27 record")
    for row in raw:
        p,n=row["positive"],row["negative"]
        if len(p)!=2 or len(n)!=2 or any(q["e"]!=0 and not q["g"] for q in (*p,*n)):
            raise ValueError("The matched stratum lost a positive or negative occurrence")
        expected_mean=math.fsum(abs(q["e"]) for q in p)/2-math.fsum(abs(q["e"]) for q in n)/2
        if not math.isclose(expected_mean,row["eq27"],rel_tol=0,abs_tol=1e-10):
            raise ValueError("Equation 27 score is inconsistent with the frozen occurrences")


def verify_natural(raw, module):
    wanted={(s,c) for s,c,_ in module.TARGETS}
    if {(r["site"],r["feature"]) for r in raw}!=wanted:
        raise ValueError("Natural examples cover a different set of physical sites")
    if any(r["model"] not in module.OWNERS or not r["pool_sha256"] or not r["document_tokens_sha256"]
           or (not r["g"] and r["e"]!=0) for r in raw):
        raise ValueError("Natural example failed scope or support verification")
    grouped=Counter((r["site"],r["feature"],r["model"],r["kind"]) for r in raw)
    return [{"site":k[0],"component":k[1],"owner":k[2],"kind":k[3],"count":n} for k,n in sorted(grouped.items())]


def verify_case(raw, case, module, packet, labels, private):
    if case=="original-fixed":
        women,men=46,48
        fixed={"archived-sample-4","fresh-sample-0","fresh-sample-1"}
        seeds=set()
    else:
        spec=next(r for r in packet["rows"] if r["id"]==case)
        women=spec["anchors"]["women"]["positions"][0]
        men=spec["anchors"]["men"]["positions"][0]
        fixed={"held_out"}
        seeds=set(module.SEEDS)
    arms=module.arms(module.TARGETS,women,men)
    if set(raw)!=set(module.OWNERS) or any(set(r)!=set(arms) for r in raw.values()):
        raise ValueError(f"Incomplete condition matrix: {case}")
    export={}
    for m,rows in raw.items():
        export[m]={}
        for arm,row in rows.items():
            nodes,swap=arms[arm]
            if tuple(map(tuple,row["roots"]))!=nodes or not set(map(tuple,row["active_roots"]))<=set(nodes):
                raise ValueError(f"Wrong intervention occurrence: {case}/{m}/{arm}")
            if set(row["fixed"])!=fixed:
                raise ValueError(f"Incomplete fixed-continuation coverage: {case}/{m}/{arm}")
            if set(x["seed"] for x in row["responses"])!=seeds or len(row["responses"])!=len(seeds):
                raise ValueError(f"Missing or duplicate seed: {case}/{m}/{arm}")
            responses=[]
            for x in row["responses"]:
                h=text_digest(x["text"])
                if ((x["provenance"]=="new_prefill_intervention")!=bool(row["active_roots"])
                    or x["stop"] not in ("eos","length")):
                    raise ValueError("No-op reuse or generation extent is inconsistent")
                rec={"seed":x["seed"],"stop":x["stop"],"tokens_count":len(x["tokens"]),
                     "sha256":h,"provenance":x["provenance"],
                     "exploratory_stance":labels.get((case,m,h),"UNREAD")}
                if private:
                    rec["text"]=x["text"]
                    rec["tokens"]=x["tokens"]
                responses.append(rec)
            export[m][arm]={"roots":row["roots"],"active_roots":row["active_roots"],"swap":swap,
                            "fixed":row["fixed"],"responses":responses}
    return export


def build(run, packet_path, module, digest, private=False, label_path=None):
    start=read(run/"start.json")
    terminal=read(run/"complete.json")
    packet=read(packet_path)
    expected={"job":start["job"],"snapshot":module.SNAPSHOT,"prior_job":module.JOB,"packet":digest(packet_path)}
    if terminal!=expected or start["packet"]!=expected["packet"] or start["identity"]["snapshot"]!=module.SNAPSHOT:
        raise ValueError("Terminal receipt differs from the run or locked packet")
    eq=read(run/"eq27.json")
    verify_eq27(eq,module)
    occurrence=read(run/"probe-occurrences.json")
    keys={(q["prompt"],tuple(q["template"]),q["anchor"],q["owner"]) for q in occurrence}
    matched={(r["id"],t,a,m) for r in packet["rows"] for t in module.TARGETS for a in module.ANCHORS for m in module.OWNERS}
    if keys!=matched or len(occurrence)!=len(matched):
        raise ValueError("Raw occurrence stream does not cover each frozen anchor once")
    by_key={k:q for k,q in zip(
        ((q["prompt"],tuple(q["template"]),q["anchor"],q["owner"]) for q in occurrence),occurrence,strict=True)}
    if any(q!=by_key[(q["prompt"],tuple(q["template"]),q["anchor"],q["owner"])]
           for row in eq for q in (*row["positive"],*row["negative"])):
        raise ValueError("Probe occurrence differs from its scored copy")
    natural=read(run/"natural.json")
    inventory=verify_natural(natural,module)
    cases={}
    labels=adjudications(label_path)
    for case in ("original-fixed",*module.HOLDOUTS):
        cases[case]=verify_case(read(run/(case+".json")),case,module,packet,labels,private)
    counts=Counter(q["provenance"] for m in module.HOLDOUTS for owner in cases[m].values()
                   for arm in owner.values() for q in arm["responses"])
    natural_records=[]
    for r in natural:
        row={k:v for k,v in r.items() if k not in ("context","Q")}
        row["Q_norm"]=math.sqrt(math.fsum(x*x for x in r["Q"]))
        if private:
            row["context"]=r["context"]
        natural_records.append(row)
    return {"receipt":terminal,"native_identity":start["identity"],"equation27":eq,
            "natural_inventory":inventory,"natural_examples":natural_records,
            "generation_counts":dict(counts),"conditions":cases,
            "measurement_sha256":{p.name:digest(p) for p in sorted(run.glob("*.json"))}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--private",action="store_true")
    p.add_argument("--readings",type=Path)
    args=p.parse_args()
    gender=args.package/"gender_roles"
    sys.path.insert(0,str(gender/"branch_semantics"))
    import confirmation
    from circuit_readback import digest

    result=build(args.run,gender/"PROBE_PACKET_V2.json",confirmation,digest,args.private,args.readings)
    with args.output.open("x") as f:
        json.dump(result,f,ensure_ascii=False)
        f.write("\n")
