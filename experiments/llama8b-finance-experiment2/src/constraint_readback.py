"""Read verified incremental and terminal eight-family receipts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from advisory_trace_readback import graph_record
from constraint_run import response_classification
from discovery_core import eq27
from freeze_tasks import digest, read
from verify_trace import verify_output


def readback(packet_path,path):
    p=read(packet_path)
    head=read(path/"start.json")
    if head["packet_sha256"]!=digest(packet_path) or read(path/"parity.json")["status"]!="PASS":
        raise ValueError("Packet identity or native parity failed")
    end_path=path/"complete.json"
    end=read(end_path) if end_path.exists() else None
    if end and (end["packet_sha256"]!=head["packet_sha256"] or end["job"]!=head["job"] or
                end["native_hashes"]!=p["expected_native_hashes"] or end["snapshot"]!=head["snapshot"]):
        raise ValueError("Terminal provenance mismatch")
    results={}
    for c in p["tasks"]:
        id_=c["id"]
        paths={k:path/k/f"{id_}.json" for k in ("native","graphs","confirmation")}
        z={}
        if paths["native"].exists():
            n=read(paths["native"])
            if n["id"]!=id_ or set(n["responses"])!={"base","finance"}:
                raise ValueError("Missing paired native response")
            for m,r in n["responses"].items():
                expected_hash=sha256(json.dumps(c["prefix_ids"]).encode()).hexdigest()
                if (r["id"]!=id_ or r["prefix_sha256"]!=expected_hash or
                    r["classification"]!=response_classification(c,r["text"])):
                    raise ValueError(f"Native receipt drift for {id_}/{m}")
            z["native"]=n["responses"]
        if paths["graphs"].exists():
            graph=graph_record(c,paths["graphs"])
            if graph["completion"]=="COMPLETE":
                z["graph"]=graph
                original=read(paths["graphs"])["view"]
                roots={tuple(x["root"]) for x in original["causal"]}
                z["root_states"]=[x for x in original["states"] if tuple(x["instance"]) in roots]
        if paths["confirmation"].exists():
            r=read(paths["confirmation"])
            if r["id"]!=id_:
                raise ValueError("Misbound intervention receipt")
            for x in r["edits"]:
                if x["active"]:
                    verify_output(x["output"])
                elif x["output"] is not None:
                    raise ValueError("Inactive component has an intervention output")
            for x in r["prior"]+r["motifs"]:
                for k in ("output","source_output"):
                    if x.get(k) is not None:
                        verify_output(x[k])
            z["edits"]={k:r[k] for k in ("baseline","edits","prior","motifs")}
        if z:
            results[id_]=z
    probes=[]
    receipt=path/"eq27.json"
    if receipt.exists():
        saved=read(receipt)
        if saved["hypothesis_sha256"]!=digest(path/"hypotheses.json"):
            raise ValueError("The original probes do not bind the frozen hypothesis")
        probes=saved["eq27"]
        for q in probes:
            if q["score"]!=eq27(*( [x[3] for x in q[k]] for k in ("P","N"))):
                raise ValueError("Equation 27 changed on readback")
            if any(not active and e!=0. for k in ("P","N") for _,_,active,e in q[k]):
                raise ValueError("Nonzero read at an inactive occurrence")
    if end:
        for key,field in (("native","native"),("confirmation","edits")):
            if set(end[key])!={i for i,z in results.items() if field in z}:
                raise ValueError("Terminal coverage differs from durable receipts")
        expected={x["id"] for x in end["graphs"] if x["status"]=="COMPLETE"}
        if expected!={i for i,z in results.items() if "graph" in z}:
            raise ValueError("Terminal graph inventory differs")
    return {"job":head["job"],"packet_sha256":head["packet_sha256"],
            "status":"TERMINAL" if end else "PROVISIONAL_IN_PROGRESS","results":results,"equation27":probes}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packet","result","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    atomic_json(a.out,readback(a.packet,a.result))
