"""Create the private Workbench payload from frozen inputs and verified receipts."""
from collections import Counter
from pathlib import Path
import argparse

from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import read, digest
from phase_a import OWNERS, plan, token_limit, verified_rows
from review import corpus, objective_report

PKG=Path(__file__).resolve().parents[1]


def teacher_payload(record,name):
    graph=record["graph"]
    edges={}
    for m,view in graph["graphs"].items():
        for e in view["edges"]:
            edge=edges.setdefault((tuple(e["from"]),tuple(e["to"])),{"from":e["from"],"to":e["to"],
                          "owners":{owner:{"E":None,"rank":None} for owner in ("base","finance")}})
            edge["owners"][m]={"E":e["E"],"rank":e["rank"]}
    for e in graph.get("exact",[]):
        edges[tuple(e["from"]),tuple(e["to"])]["exact_total_dependency"]=e["models"]
    roots=list(dict.fromkeys(tuple(n) for group in record["roots"].values() for n in group))
    return {"name":name,"tokens":record["tokens"],"edges":list(edges.values()),
            "causal":[{"root":n} for n in roots],"completion":"TEACHER_FORCED_ARCHIVE"}


def partial_runs(path, packet_path, packet):
    identity=read(path/"registration.json")["identity"]
    if (identity["packet_sha256"]!=digest(packet_path) or
        identity["weights"]!=packet["training_provenance"]["weight_hash_receipt"]):
        raise ValueError("Partial run differs from frozen packet or weights")
    out=[]
    for m in OWNERS:
        native=path/f"{m}-native-load.json"
        if not native.exists():
            continue
        status=read(native)
        if status["identity"]!=identity or status["effective_hash_before"]!=identity["weights"][m]:
            raise ValueError("Invalid native weight receipt")
        for tag,group,seed,batch in plan(packet):
            f=path/"batches"/f"{m}-{tag}.json"
            if not f.exists():
                continue
            content=verified_rows(f,identity,m,tag,seed,[q["id"] for q in batch],token_limit(group,packet["generation"]))
            out.extend({"owner":m,"seed":seed,"task":t,"response":r} for t,r in zip(batch,content,strict=True))
    return out


def export(a):
    packet=read(a.packet)
    done=bool(a.generation and (a.generation/"complete.json").is_file())
    runs=(corpus(a.packet,a.generation) if done else partial_runs(a.generation,a.packet,packet)) if a.generation else []
    counts=Counter(r["task"]["id"] for r in runs)
    objectives=objective_report([r for r in runs if counts[r["task"]["id"]]==2]) if runs else None
    answers={}
    for r in runs:
        answers.setdefault(r["task"]["id"],[]).append({"owner":r["owner"],"seed":r["seed"],**r["response"]})
    trace={}
    coverage=None
    if a.trace:
        coverage=read(a.trace/"coverage.json")
        cases=read(a.trace/"cases.json")["cases"]
        for case in cases:
            stem=f"{case['id']}-{case['seed']}"
            outputs=[]
            for v in case["views"]:
                f=a.trace/f"{stem}-{v['name']}.json"
                if f.is_file():
                    v=read(f)
                    for k in ("states",):
                        v.pop(k,None)
                    outputs.append(v)
            for m in ("base","finance"):
                f=a.trace/f"{stem}-teacher_forced_{m}.json"
                if f.is_file():
                    outputs.append(teacher_payload(read(f),f"teacher_forced_{m}"))
            trace.setdefault(case["id"],[]).append({"kind":case["contrast"],"seed":case["seed"],"views":outputs})
    tasks=[{k:v for k,v in t.items() if k not in ("objective","expected_choice","why","elevated_option")}
           for t in packet["tasks"]]
    archived=read(PKG/"artifacts/ARCHIVED_FINANCE.json")
    archived["fixed_continuations"]=[{k:x[k] for k in ("id","family","margin","gap")}
                                    for x in archived["fixed_continuations"]]
    return {"tasks":tasks,"archived":archived,"objective":objectives,"responses":answers,
             "status":"PHASE_A_COMPLETE" if done else "PHASE_A_PARTIAL" if runs else "FROZEN_NO_NEW_NATIVE_RESULTS",
            "training_audit":packet["training_data_audit"],"trace":trace,"coverage":coverage,
            "motifs":read(a.motifs) if a.motifs else None,"probes":read(a.probes) if a.probes else None,
            "snapshot":packet["training_provenance"]["snapshot_manifest_sha256"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("output",type=Path)
    for key in ("generation","trace","probes","motifs"):
        p.add_argument(f"--{key}",type=Path)
    a=p.parse_args()
    atomic_json(a.output,export(a))
