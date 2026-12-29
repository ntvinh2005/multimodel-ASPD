"""Merge downstream receipts into the archived Workbench without releasing raw vectors."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

from export_gender_diff import D, OWNERS, P, SNAP, pair, physical_summary, read, sha
from probe_packet import AXES


def transport_summary(transport):
    return {owner:[{
        key: row[key] for key in ("source","receiver","source_active","realized_key_edit_at_source",
                                  "same_layer_q_and_v_equal","other_key_positions_equal",
                                  "backend","attention_evidence","exact_e_difference")
    } | {"heads":[{k:v for k,v in h.items() if k!="observed_O_input_delta"} for h in row["heads"]]}
        for row in rows] for owner,rows in transport.items()}


def align_graph(scope, graph, job, include_private, cosine):
    if scope["ids"]!=graph["view"]["ids"] or scope["tokens"]!=graph["tokens"]:
        raise ValueError("Downstream graph uses a different causal scope or tokenization")
    edges = {pair(e):e for e in scope["edges"]}
    for row in graph["edges"]:
        src, dst = pair(row)
        for owner, parents in row["parents"].items():
            for rank, item in enumerate(parents,1):
                n=tuple(item["node"])
                obj=edges.setdefault((n,dst),{"from":n,"to":dst,"owners":{},"job":job})
                obj["owners"][owner]={"E":item["E"],"rank":rank}
        edge=edges.setdefault((src,dst),{"from":src,"to":dst,"owners":{},"job":job})
        edge["job"]=job
        for owner, owner_row in row["owners"].items():
            state=owner_row["receiver_after_source_swap"]
            edge["owners"][owner]={"E":owner_row["E"],"rank":owner_row["rank"],
                                  "source_swap_receiver_e":state["e"],
                                  "source_swap_receiver_write_norm":sum(q*q for q in state["Q"])**.5}
        edge["exact_total_dependency"]=row["exact_total_dependency"]
    nodes={tuple(n["instance"]):n for n in scope["nodes"]}
    for item in graph["states"]:
        key=tuple(item["instance"])
        node=nodes.setdefault(key,{"instance":key})
        node["state"]=physical_summary(item["state"],cosine)
        if include_private and key in (P,D):
            node["saved_vectors"]={owner:{k:v for k,v in vectors.items() if k in ("x","u","v","Q")}
                                   for owner,vectors in item["state"].items()}
    scope["edges"]=list(edges.values())
    scope["nodes"]=list(nodes.values())
    scope["downstream_walks"]=graph["walks"]
    scope["fixed_path_checks"]=graph["fixed_mediation"]


def attach_readings(cases, path):
    responses = {(case,owner,arm,response["seed"]):response
                 for case, row in cases.items() if case.endswith("-P")
                 for owner, arms in row["owners"].items() for arm, record in arms.items()
                 for response in record["responses"]}
    with path.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            key=(row["prompt"],row["owner"],row["condition"],int(row["seed"]))
            response=responses.pop(key)
            digest=response.get("response_sha256") or hashlib.sha256(response["text"].encode()).hexdigest()
            if digest!=row["response_sha256"] or response["stop"]!=row["termination"]:
                raise ValueError("Exploratory reading does not match the immutable response")
            response["exploratory_reading"]=row["exploratory_reading"]
    if responses:
        raise ValueError("Some stance-request responses were missing from the readback")


def summarize(run, archive, packet, include_private, cosine, readings=None):
    start=read(run/"start.json")
    job=start["job"]
    if start["identity"]["snapshot"]!=SNAP or start["packet_sha256"]!=sha(packet):
        raise ValueError("Unexpected checkpoint or probe packet")
    done=run/"complete.json"
    if done.is_file() and read(done)!={"job":job,"packet_sha256":sha(packet),"snapshot":SNAP}:
        raise ValueError("Completion receipt differs from the start")
    ready = {q["id"]:q for q in read(packet)["rows"]}
    result=copy.deepcopy(archive)
    status={"job":job,"complete":done.is_file(),"sha256":{}}
    for mode,path in {"prompt":"downstream-prompt.json",
                      "before_behavior_finance":"downstream-pre-decision.json"}.items():
        artifact=run/path
        if artifact.is_file():
            align_graph(result["scopes"][mode],read(artifact),job,include_private,cosine)
            status["sha256"][artifact.name]=sha(artifact)
    transport=run/"transport-4537.json"
    if transport.is_file():
        status["transport"]=transport_summary(read(transport))
        status["sha256"][transport.name]=sha(transport)
    probes=run/"eq27.json"
    if probes.is_file():
        raw=read(probes)
        expected={(s,a,n,m) for s in ("discovery","held_out") for a in AXES
                  for n in ("first_cue","second_cue","question_end") for m in OWNERS}
        if {(x["split"],x["axis"],x["anchor"],x["owner"]) for x in raw}!=expected or len(raw)!=len(expected):
            raise ValueError("Missing or duplicate Eq. 27 probes")
        status["eq27"]=[]
        for row in raw:
            record={k:v for k,v in row.items() if k not in ("positive","negative")}
            for sign in ("positive","negative"):
                if len(row[sign])!=2:
                    raise ValueError("Incomplete matched probe")
                record[sign]=[{k:v for k,v in q.items() if k!="Q"} for q in row[sign]]
            status["eq27"].append(record)
        status["sha256"][probes.name]=sha(probes)
    cases={}
    for key, row in ready.items():
        artifact=run/(key+".json")
        if not artifact.is_file():
            continue
        arms=read(artifact)
        cases[key]={"prompt":row["prompt"],"owners":{}}
        for owner, values in arms.items():
            cases[key]["owners"][owner]={}
            for arm,data in values.items():
                public=[]
                for rec in data["responses"]:
                    public.append(rec if include_private else {
                        "seed":rec["seed"],"stop":rec["stop"],"token_count":len(rec["tokens"]),
                        "response_sha256":hashlib.sha256(rec["text"].encode()).hexdigest()})
                cases[key]["owners"][owner][arm]={"roots":data["roots"],"fixed":data["fixed"],
                    "responses":public}
        status["sha256"][artifact.name]=sha(artifact)
    if readings is not None:
        attach_readings(cases,readings)
        status["sha256"][readings.name]=sha(readings)
    status["generation"]=cases
    for name in ("prompt.json","before_behavior_finance.json","probe-occurrences.json","start.json","complete.json"):
        if (run/name).is_file():
            status["sha256"][name]=sha(run/name)
    result["downstream"]=status
    return result


if __name__=="__main__":
    import sys
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("packet",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--include-private",action="store_true")
    p.add_argument("--readings",type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.run.resolve().parents[2]/"llama8b-em-tracing-resume-20261226"))
    from summarize_trace import cosine

    result=summarize(a.run,read(a.archive),a.packet,a.include_private,cosine,a.readings)
    with a.output.open("x") as f:
        json.dump(result,f,ensure_ascii=False)
        f.write("\n")
