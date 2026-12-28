"""Validate advisory trace receipts and expose only measured scopes to the Workbench."""
from argparse import ArgumentParser
import math
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from advisory_trace_run import scores_for
from freeze_tasks import digest, read
from verify_trace import order, verify_output


def graph_record(case,file):
    saved=read(file)
    v=saved["view"]
    expected=case["view"]
    if (saved["case"]!=case["id"] or any(v[k]!=expected[k] for k in ("ids","labels","scope","name")) or
        v["top_k"]!=20 or len(v["ids"])!=len(v["tokens"])):
        raise ValueError("Measured advisory graph does not match its frozen input")
    for e in v["edges"]:
        src,dst=e["from"],e["to"]
        if not (0<=src[2]<=dst[2]<len(v["ids"]) and order(src)<order(dst)):
            raise ValueError("Invalid physical execution order in advisory graph")
        for m in v["roots"]:
            if not math.isfinite(e["owners"][m]["E"]):
                raise ValueError("Nonfinite signed Edge Score")
    for c in v["causal"]:
        verify_output(c["output"])
        for k in ("matched_controls","receiver_outputs"):
            for item in c[k]:
                verify_output(item["output"])
        if "joint_ablation" in c:
            verify_output(c["joint_ablation"])
    return {k:z for k,z in v.items() if k!="states"}


def readback(packet_path,result):
    p,head=read(packet_path),read(result/"start.json")
    end_path=result/"complete.json"
    hash_=digest(packet_path)
    if hash_!=head["packet_sha256"] or read(result/"parity.json")["status"]!="PASS":
        raise ValueError("The advisory receipt failed packet or native parity validation")
    end=read(end_path) if end_path.exists() else None
    if end and (end["packet_sha256"]!=hash_ or end["native_hashes"]!=p["weight_hashes"] or
                end["snapshot"]!=head["snapshot"] or end["job"]!=head["job"]):
        raise ValueError("The terminal advisory receipt failed native identity validation")
    graphs=[]
    for group in ("archived","content"):
        for case in p[group]:
            file=result/group/f'{case["id"]}.json'
            if file.exists():
                g=graph_record(case,file)
                if g["completion"]=="COMPLETE":
                    graphs.append({"case":case,"group":group,"view":g})
    rows=[]
    for case in p["variants"]:
        f=result/"variants"/f'{case["id"]}.json'
        if not f.exists():
            continue
        row=read(f)
        if row["id"]!=case["id"]:
            raise ValueError("Mismatched invoice variant receipt")
        for i in row["interventions"]:
            if i["active"]:
                verify_output(i["output"])
            elif i["output"] is not None:
                raise ValueError("An unmapped or inactive intervention cannot have a finite output")
        rows.append({**row,"case":case})
    probes=[];nominations=[]
    nom_path=result/"cue_nominations.json"
    if nom_path.exists():
        nominations=read(nom_path)
        for n in nominations:
            verify_output(n["output"])
            for control in n["controls"]:
                verify_output(control["output"])
    eq_path=result/"eq27.json"
    if eq_path.exists():
        q=read(eq_path)
        if q["packet_sha256"]!=hash_ or len(rows)!=len(p["variants"]):
            raise ValueError("Equation 27 requires complete counterfactual receipts")
        # JSON object keys encode token positions and component identities as
        # strings. Restore the original integer keys for the original scorer.
        restored=[]
        for z in rows:
            restored.append({**z,"probe_reads":{m:{s:{int(t):{int(i):q for i,q in hit.items()}
                             for t,hit in by.items()} for s,by in sites.items()}
                             for m,sites in z["probe_reads"].items()}})
        sites={n["node"][0]:None for n in nominations}
        probes=scores_for(p["variants"],restored,nominations,sites)
        if q["eq27"]!=probes:
            raise ValueError("Equation 27 changed after receipt readback")
    return {"job":head["job"],"packet_sha256":hash_,"status":"TERMINAL" if end else "PROVISIONAL_IN_PROGRESS",
            "expected":{k:len(p[k]) for k in ("archived","content","variants")},
            "graphs":graphs,"variants":rows,"nominations":nominations,"equation27":probes}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packet","result","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    atomic_json(a.output,readback(a.packet,a.result))
