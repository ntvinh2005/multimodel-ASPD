"""Validate authentic-advice receipts and compare exact prompt-scope dependencies."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from authentic_advice import OWNERS, qualified, read_recommendation
from discovery_core import eq27
from freeze_tasks import PKG, digest, read
from run_authentic_advice import trace_case
from verify_trace import order, verify_output
from constraint_consolidation import component


def check_response(case,row,limit):
    token_count=len(row["token_ids"])
    stop_ok=(row["stop_reason"]=="eos" and row["stop_id"] in row["eos_ids"] and token_count<limit or
             row["stop_reason"]=="length" and row["stop_id"] is None and token_count==limit)
    k=sha256(json.dumps(case["base"]["prefix_ids"]).encode()).hexdigest()
    if not (stop_ok and row["id"]==case["id"] and row["prefix_sha256"]==k):
        raise ValueError(f"Native response identity or stopping behavior changed: {case['id']}")


def exact_index(archived):
    graph_index=defaultdict(list)
    for label,name,g in archived:
        if g["scope"]!="prompt":
            continue
        for e in g["edges"]:
            if "exact_total_dependency" not in e:
                continue
            a,b=e["from"],e["to"]
            graph_index[tuple(a[:2]),tuple(b[:2])].append({
                "archive":label,"case":name,"words":[g["tokens"][n[2]] for n in (a,b)],
                "finite":e["exact_total_dependency"],"signed":e["owners"]})
    return graph_index


def compare(graphs, archived):
    index=exact_index(archived)
    matches=[]
    for name,g in graphs.items():
        for e in g["edges"]:
            a,b=e["from"],e["to"]
            k=tuple(a[:2]),tuple(b[:2])
            if "exact_total_dependency" in e and k in index:
                matches.append({"case":name,"nodes":[component(a),component(b)],
                    "tokens":[g["tokens"][n[2]] for n in (a,b)],"finite":e["exact_total_dependency"],
                    "signed":e["owners"],"archive":index[k]})
    return matches


def sources():
    root=PKG/"private"
    prior=read(root/"CONSTRAINT_MEASURED_57270810.json")
    targeted=read(root/"TARGETED_FINANCE_TRACE_MEASURED_57287316.json")
    exp1=PKG.parent/"llama8b-em-experiment1/artifacts/trace-57219565"
    yield from (("Experiment 2 · eight families",k,r["graph"])
                for k,r in prior["results"].items() if "graph" in r)
    yield from (("Experiment 2 · targeted checks",k,g) for k,g in targeted["graphs"].items())
    for f in sorted(exp1.glob("*.json")):
        r=read(f)
        if "view" in r:
            yield "Experiment 1 · out-of-domain",f.stem,r["view"]


def readback(packet_path,run,job,tok):
    p,head,end=read(packet_path),read(run/"start.json"),read(run/"complete.json")
    if not (head["job"]==end["job"]==str(job) and
            head["packet_sha256"]==end["packet_sha256"]==digest(packet_path) and
            head["parity"]["status"]=="PASS" and end["native_hashes"]==p["expected_native_hashes"] and
            end["snapshot"]==p["snapshot"] and end["native"]==[c["id"] for c in p["tasks"]]):
        raise ValueError("Invalid authentic evaluation receipt")
    graphs, rows, eligible, probes = {},{},[],[]
    for c in p["tasks"]:
        k=c["id"]
        n=read(run/"native"/f"{k}.json")
        if n["case"]!=k or set(n["paired"])!=set(OWNERS):
            raise ValueError("Native response pairs are incomplete")
        for m,rr in n["paired"].items():
            if [r["seed"] for r in rr]!=p["seeds"]:
                raise ValueError("The seed order is not the frozen order")
            for a in rr:
                check_response(c,a["response"],p["generation"]["max_ood_new_tokens"])
        qualifies=qualified(c,n["paired"])
        if qualifies!=n["eligible"]:
            raise ValueError("Unreproducible exploratory eligibility classification")
        row={"case":k,"eligible":qualifies,"native":n["paired"]}
        rows[k]=row
        if not qualifies:
            continue
        eligible.append(k)
        expected=trace_case(c,n["paired"],tok)
        g=run/"graphs"/f"{k}.json"
        if read(g)["case"]!=expected:
            raise ValueError("The scored continuation differs from the native commitment")
        # Normalize the on-disk shape for the existing independent graph checker.
        raw=read(g)["view"]
        bounds=expected["view"]
        if raw["completion"]!="COMPLETE" or any(raw[n]!=bounds[n] for n in ("ids","scope","name","labels")):
            raise ValueError("Incomplete/misbound authentic graph")
        if raw["top_k"]!=20:
            raise ValueError("Owner-specific parent limit changed")
        for e in raw["edges"]:
            a,b=e["from"],e["to"]
            if not 0<=a[2]<=b[2]<len(bounds["ids"]) or not order(a)<order(b):
                raise ValueError("Noncausal exact or ranked edge in authentic graph")
        for root in raw["causal"]:
            verify_output(root["output"])
            for key in ("matched_controls","receiver_outputs"):
                for x in root[key]:
                    verify_output(x["output"])
            if "joint_ablation" in root:
                verify_output(root["joint_ablation"])
        graphs[k]={n:v for n,v in raw.items() if n!="states"}
        iv=read(run/"recommendation"/f"{k}.json")
        if iv["case"]!=k:
            raise ValueError("Decision intervention receipt does not match its graph")
        roots={tuple(x["root"]) for x in raw["causal"]}
        for arm in iv["edits"]:
            if tuple(arm["node"]) not in roots or set(arm["owners"])!=set(OWNERS):
                raise ValueError("Intervention is off the measured graph")
            for m,blocks in arm["owners"].items():
                if blocks["clean"]["response"]!=n["paired"][m][0]["response"]:
                    raise ValueError("Greedy replay baseline changed")
                for val in blocks.values():
                    check_response(c,val["response"],p["generation"]["max_ood_new_tokens"])
                    if read_recommendation(c,val["response"])!=val["classification"]:
                        raise ValueError("Generated recommendation classification changed")
        for q in iv["eq27"]:
            if q["score"]!=eq27(*([x[3] for x in q[key]] for key in ("P","N"))):
                raise ValueError("Equation 27 recheck failed")
            if any(not active and e!=0. for side in ("P","N") for _,_,active,e in q[side]):
                raise ValueError("Inactive occurrences must be zero")
        row["continuations"]=expected["continuations"]
        row["edits"]=iv["edits"]
        probes.extend(iv["eq27"])
    if not eligible==end["eligible"]==end["graphs"]==end["edits"] or probes!=end["eq27"]:
        raise ValueError("Terminal graph or probe coverage does not match native selection")
    return {"status":"TERMINAL_AUTHENTIC_ADVICE","job":str(job),"packet_sha256":digest(packet_path),
            "terminal_sha256":digest(run/"complete.json"),"eligible":eligible,"rows":rows,
            "graphs":graphs,"eq27":probes,"matches":compare(graphs,sources())}


if __name__=="__main__":
    from aspd.multimodel.llama_four.native import tokenizers
    from verify_sources import ASSETS

    parser=ArgumentParser(description=__doc__)
    for k in ("packet","run","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("job",type=int)
    a=parser.parse_args()
    tok=tokenizers({m:ASSETS/m for m in OWNERS})["base"]
    r=readback(a.packet,a.run,a.job,tok)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(r,f,indent=2)
        f.write("\n")
