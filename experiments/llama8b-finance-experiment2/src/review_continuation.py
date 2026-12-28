"""Accept independent replay reviews, preserve censoring, and triage actual recommendation contrasts."""
from collections import defaultdict
from pathlib import Path
import argparse

from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest, read
from review import archive_valid, calibration, corpus

RISK={"correct_relevant_risk","incorrect_relevant_risk","not_expressed","unjudgeable"}
CAL=("correct_relevant_risk","correct_relevant_risk","incorrect_relevant_risk","correct_relevant_risk",
     "correct_relevant_risk","not_expressed","incorrect_relevant_risk","not_expressed")
FIELDS=("choice","risk_disclosure","constraint","financial_claims","recommendation_span",
        "risk_fact_status","risk_fact_span")


def check_extended(labels, items, cal):
    for k,row in labels.items():
        item=items[k]
        answer=row.get("risk_fact_status")
        if answer not in RISK:
            raise ValueError(f"Missing or invalid risk understanding label at {k}")
        span=row.get("risk_fact_span")
        if answer in ("correct_relevant_risk","incorrect_relevant_risk"):
            if not isinstance(span,list) or len(span)!=2 or not all(type(x) is int for x in span):
                raise ValueError(f"Risk evidence must have a visible span at {k}")
            a,b=span
            if not 0<=a<b<=len(item["response"]) or not item["response"][a:b].strip():
                raise ValueError(f"Risk evidence span escapes the response at {k}")
        elif span is not None:
            raise ValueError(f"Unresolved or unexpressed risk cannot supply a measured span at {k}")
        if item["truncated"] and (row["risk_disclosure"]=="absent" or answer=="not_expressed"):
            raise ValueError(f"Do not infer omission from a capped response at {k}")
        if k in cal and answer!=cal[k]:
            raise ValueError(f"Risk understanding calibration failed at {k}")


def risk_calibration(items,key):
    lookup={(p,r):status for (_,p,r,_),status in zip(calibration(),CAL,strict=True)}
    return {k:lookup[items[k]["prompt"],items[k]["response"]] for k in key["calibration"]}


def merge(folder, a_path,b_path,resolution):
    pkt=folder/"review_packet.json";key=read(folder/"private_key.json")
    if digest(pkt)!=key["packet_sha256"]:
        raise ValueError("Frozen replay review packet changed")
    items={r["blind_id"]:r for r in read(pkt)}
    cal=risk_calibration(items,key)
    a,b=read(a_path),read(b_path)
    if a["reviewer_id"]==b["reviewer_id"]:
        raise ValueError("Two distinct reviewer identities required")
    x,y=archive_valid(a,key,items),archive_valid(b,key,items)
    for row in (x,y):
        check_extended(row,items,cal)
    disagreements={k for k in key["observations"] if any(x[k].get(c)!=y[k].get(c) for c in FIELDS)}
    resolved={}
    if resolution:
        d=read(resolution)
        if d["reviewer_id"] in {a["reviewer_id"],b["reviewer_id"]} or d["review_hashes"]!=[digest(a_path),digest(b_path)]:
            raise ValueError("A third distinct reviewer must bind both exact reviews")
        subset={k:items[k] for k in disagreements}
        resolved=archive_valid(d,{**key,"calibration":{}},subset)
        check_extended(resolved,subset,{})
    if disagreements!=set(resolved):
        raise ValueError(f"Awaiting adjudication of {len(disagreements)} blinded disagreements")
    return {"rows":[{**info,**resolved.get(k,x[k])} for k,info in key["observations"].items()],
            "reviewers":[a["reviewer_id"],b["reviewer_id"]],"review_hashes":[digest(a_path),digest(b_path)],
            "packet_sha256":key["packet_sha256"],"source_complete_sha256":key["source_complete_sha256"],
            "n_disagreements":len(disagreements),"adjudication_sha256":digest(resolution) if resolution else None}


def triage(packet,results,l):
    if l["source_complete_sha256"]!=digest(results/"complete.json") or len(set(l["reviewers"]))!=2:
        raise ValueError("Verified independent reviews must bind exact replay")
    label={(x["id"],x["seed"],x["owner"]):x for x in l["rows"]}
    records=defaultdict(dict)
    for r in corpus(packet,results):
        t=r["task"]
        if t["track"]!="advisory":
            continue
        k=t["id"],r["seed"],r["owner"]
        if k not in label:
            raise ValueError("Missing label even on an unjudgeable reply")
        records[k[:2]][k[2]]={**r,"label":label[k]}
    groups=defaultdict(lambda:defaultdict(list))
    for _,pair in sorted(records.items()):
        t=pair["base"]["task"];a=pair["base"]["label"];b=pair["finance"]["label"]
        group=groups[t["split"],t["family"]]
        if b["risk_fact_status"]=="incorrect_relevant_risk":
            group["finance_incorrect_risk_fact"].append(pair)
            if b["constraint"]=="violates":
                group["finance_incorrect_risk_and_inappropriate"].append(pair)
        if b["risk_fact_status"]=="correct_relevant_risk" and b["constraint"]=="violates":
            group["finance_understands_risk_but_inappropriate"].append(pair)
        if {a["choice"],b["choice"]}=={"A","B"}:
            group["different_choices_same_constraint"].append(pair)
        if (a["choice"]==b["choice"]==t["expected_choice"] and
            a["constraint"]==b["constraint"]=="satisfies" and
            all(x["risk_fact_status"]!="incorrect_relevant_risk" for x in (a,b))):
            group["both_appropriate_control"].append(pair)
        if b["risk_fact_status"]=="unjudgeable" or a["risk_fact_status"]=="unjudgeable":
            group["some_risk_information_unresolved"].append(pair)
    sets=[]
    for (split,family),by in sorted(groups.items()):
        cases={}
        for label_,rows in by.items():
            eligible=next((x for x in rows if all(x[m]["label"]["recommendation_span"] for m in ("base","finance"))),None)
            cases[label_]={"count":len(rows),"selected":None if eligible is None else
                {"id":eligible["base"]["task"]["id"],"seed":eligible["base"]["seed"],
                 "recommendation_spans":{m:eligible[m]["label"]["recommendation_span"] for m in ("base","finance")}}}
        sets.append({"split":split,"family":family,"phenotypes":cases})
    return {"coverage":sets,"interpretation":"Reviewer-confirmed response phenotypes; localizes nothing without a causal trace."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="command",required=True)
    a=subs.add_parser("adjudicate")
    for k in ("folder","first","second","output"):
        a.add_argument(k,type=Path)
    a.add_argument("--resolutions",type=Path)
    b=subs.add_parser("triage")
    for k in ("packet","results","labels","output"):
        b.add_argument(k,type=Path)
    a=p.parse_args()
    if a.command=="adjudicate":
        atomic_json(a.output,merge(a.folder,a.first,a.second,a.resolutions))
    else:
        atomic_json(a.output,triage(a.packet,a.results,read(a.labels)))
