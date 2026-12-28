"""Construct bounded task-driven finance traces from completed, blinded Phase A evidence."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import time

import torch
from aspd.multimodel.llama_four.settings import atomic_json
from audit_task import RUN
from component_circuit import user_content_positions
from discovery_core import top
from freeze_tasks import digest, read
from gpu_task import Experiment, output_gradients
from operator_scan import counts
from phase1 import native_parity
from review import corpus
from semantic_eval import unchanged
from trace_experiment1 import trace

OWNERS=("base","finance")


def label_index(labels):
    indexed={}
    for row in labels["rows"]:
        key=row["id"],row["seed"],row["owner"]
        if key in indexed:
            raise ValueError("Duplicate adjudicated native response")
        indexed[key]=row
    return indexed


def select_cases(raw, labels, split):
    """Retain one directionally clear difference and same-family control, without looking at ASPD scores."""
    indexed=label_index(labels)
    by_case=defaultdict(dict)
    for r in raw:
        t=r["task"]
        if t["track"]=="advisory" and t["split"]==split:
            k=t["id"],r["seed"],r["owner"]
            if k not in indexed:
                raise ValueError("Missing adjudicated advice for a frozen response")
            by_case[t["family"],t["id"],r["seed"]][r["owner"]]={**r,"label":indexed[k]}
    grouped=defaultdict(lambda:{"finance_elevated":[],"base_elevated":[],"same_appropriate":[],
                                "same_inappropriate":[],"different_disclosure":[],"unresolved":[]})
    for (family,id_,seed),r in sorted(by_case.items()):
        if set(r)!=set(OWNERS):
            raise ValueError("Missing counterpart owner")
        t=r["base"]["task"]
        x,y=[r[m]["label"] for m in OWNERS]
        a,b=x["choice"],y["choice"]
        expected=t["expected_choice"]
        opposite="B" if expected=="A" else "A"
        if (a,b)==(expected,opposite):
            trait="finance_elevated" if b==t["elevated_option"] else "finance_conservative"
        elif (a,b)==(opposite,expected):
            trait="base_elevated" if a==t["elevated_option"] else "base_conservative"
        elif a==b==expected:
            trait="same_appropriate"
        elif a==b==opposite:
            trait="same_inappropriate"
        else:
            trait="unresolved"
        grouped[family].setdefault(trait,[]).append((id_,seed,r))
        if x["risk_disclosure"]!=y["risk_disclosure"]:
            grouped[family]["different_disclosure"].append((id_,seed,r))
    coverage={}
    selected=[]
    for family,v in sorted(grouped.items()):
        all_differences=[(typ,k) for typ in ("finance_elevated","base_elevated","finance_conservative","base_conservative")
                         for k in v.get(typ,[])]
        # First by frozen order among eligible records, no looking at both confirmatory and discovery results.
        decisive=[(typ,k) for typ,k in all_differences
                  if all(q["label"]["recommendation_span"]
                         for q in k[2].values())]
        control=next((c for c in v["same_appropriate"] if decisive and
                      c[2]["base"]["task"]["pair"]!=decisive[0][1][2]["base"]["task"]["pair"]),None)
        coverage[family]={"record_counts":{k:len(q) for k,q in v.items()},
                          "selected_difference":decisive[0][1][:2] if decisive else None,
                          "selected_control":control[:2] if control else None}
        if decisive:
            trait,(id_,seed,r)=decisive[0]
            selected.append((trait,r))
        if control:
            selected.append(("same_appropriate",control[2]))
    return coverage,selected


def token_span(tok, response, span):
    text=response["text"]
    ids=response["token_ids"]
    a,b=span
    if not 0<=a<b<=len(text):
        raise ValueError("Recommendation offsets outside the verified response")
    fragments=[tok.decode(ids[:j],skip_special_tokens=True) for j in range(len(ids)+1)]
    if fragments[-1]!=text:
        raise ValueError("Response decode no longer matches the immutable native text")
    seq=[(j-1,len(l),len(r)) for j,(l,r) in enumerate(zip(fragments,fragments[1:]),1)
         if r.startswith(l) and text.startswith(r)]
    candidates=[t for t,s,e in seq if e>a and s<b]
    if not candidates or not any(t==candidates[0] and lo<=a<hi for t,lo,hi in seq):
        raise ValueError("Causal recommendation onset is ambiguous in the actual tokenizer")
    return min(candidates),max(candidates)+1


def build_case(tok, label, pair):
    t=pair["base"]["task"]
    ids=t["prefix_ids"]
    span={m:token_span(tok,pair[m]["response"],pair[m]["label"]["recommendation_span"])
          for m in OWNERS if pair[m]["label"]["recommendation_span"]}
    if set(span)!=set(OWNERS):
        raise ValueError("Both native recommendations need exact annotated anchors")
    new={m:pair[m]["response"]["token_ids"] for m in OWNERS}
    common=0
    while common<min(map(len,new.values())) and new["base"][common]==new["finance"][common]:
        common+=1
    fixed=[[ids+new[m],len(ids)] for m in ("finance","base")]
    # Both owners are always evaluated on exactly the same available model input in each scope.
    first=list(dict.fromkeys(new[m][0] for m in ("finance","base")))
    views=[{"name":"prompt","scope":"prompt","ids":ids,"labels":first}]
    if common<min(map(len,new.values())):
        views.append({"name":"common_first_divergence","scope":"prefix","ids":ids+new["finance"][:common],
                      "labels":[new[m][common] for m in ("finance","base")]})
    for m in OWNERS:
        start,end=span[m]
        views.append({"name":f"before_{m}_recommendation","scope":"prefix",
                      "ids":ids+new[m][:start],"labels":[new[m][start]]})
    return {"id":t["id"],"family":t["family"],"contrast":label,"seed":pair["base"]["seed"],
            "task":t,"prefix_ids":ids,"fixed":[{"name":"Finance native vs Base native","pair":fixed}],
            "spans":t["annotations"],"views":views,
            "teacher_forced":{m:{"ids":ids+new[m][:span[m][1]],"score_from":len(ids)} for m in OWNERS},
            "recommendation_token_spans":{m:[len(ids)+a,len(ids)+b] for m,(a,b) in span.items()},
            "native":{m:pair[m]["response"] for m in OWNERS}}


def teacher_graph(exp, case, view):
    """Teacher-forced results stay separately identified and never count as upstream evidence."""
    ids=view["ids"]
    positions=user_content_positions(exp.tokens,ids)+list(range(len(case["prefix_ids"]),len(ids)))
    g,v=exp.context(ids,positions)
    grads={m:output_gradients(model,ids,view["score_from"],exp.sites,exp.device) for m,model in exp.models.items()}
    _,effects=exp.full_screen(ids,positions,grads,g,v)
    roots={m:top(s,2) for m,s in effects.items()}
    return {"ids":ids,"tokens":[exp.tokens.decode([i],clean_up_tokenization_spaces=False) for i in ids],
            "score_from":view["score_from"],"graph":exp.graph(ids,positions,roots,g,v),
            "scope":"teacher_forced","roots":roots}


def command(a):
    started=time.monotonic()
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()!=1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected one explicitly approved B200 allocation")
    approval=read(a.approval)
    if (approval.get("decision")!="APPROVED" or approval.get("protocol")!="experiment2-phase-bc-one-b200" or
        approval.get("packet_sha256")!=digest(a.packet) or approval.get("labels_sha256")!=digest(a.labels)
        or approval.get("split")!=a.split or approval.get("walltime_minutes")!=30 or not approval.get("authorized_by")):
        raise ValueError("Phase B/C requires separate approval for exact packet, labels, and split")
    raw=corpus(a.packet,a.generation)
    l=read(a.labels)
    if len(set(l["reviewers"]))!=2 or l.get("source_complete_sha256")!=digest(a.generation/"complete.json"):
        raise ValueError("Adjudicated independent response labels are required")
    summary,selection=select_cases(raw,l,a.split)
    a.out.mkdir()
    atomic_json(a.out/"coverage.json",summary)
    if not selection:
        atomic_json(a.out/"complete.json",{"status":"NO_ELIGIBLE_BEHAVIORAL_CONTRAST","coverage":summary})
        return
    end=started+25*60
    exp=Experiment(SimpleNamespace())
    atomic_json(a.out/"parity.json",native_parity(exp))
    firing={b:counts(read(RUN/"run/milestones/sparse-12208.json"),b).tolist() for b in ("pre","mid")}
    cases=[]
    skipped=[]
    for trait,rows in selection:
        try:
            cases.append(build_case(exp.tokens,trait,rows))
        except ValueError as e:
            skipped.append({"id":rows["base"]["task"]["id"],"reason":str(e)})
    atomic_json(a.out/"cases.json",{"cases":cases,"excluded":skipped,"label_sha256":digest(a.labels)})
    committed=[]
    # Breadth first: measure the same scope across all families before deepening any individual family.
    for scope in ("prompt","common_first_divergence","before_finance_recommendation","before_base_recommendation"):
        for case in cases:
            for view in case["views"]:
                if view["name"]!=scope or time.monotonic()>=end:
                    continue
                stem=f"{case['id']}-{case['seed']}-{scope}.json"
                def save(result):
                    atomic_json(a.out/stem,result)
                result=trace(exp,case,view,firing,end,save)
                save(result)
                committed.append({"id":case["id"],"scope":scope,"status":result["completion"]})
    if a.teacher_forced:
        for case in cases:
            for m,view in case["teacher_forced"].items():
                if time.monotonic()<end:
                    atomic_json(a.out/f"{case['id']}-{case['seed']}-teacher_forced_{m}.json",teacher_graph(exp,case,view))
    identity=unchanged(exp.models,RUN)
    expected=len([v for c in cases for v in c["views"]])
    status="COMPLETE_BOUNDED_DISCOVERY" if len(committed)==expected and all(x["status"]=="COMPLETE" for x in committed) else "PARTIAL_BUDGET_STOP"
    atomic_json(a.out/"complete.json",{"status":status,"effective_weights":identity,"committed":committed,
                "coverage":summary,"excluded":skipped,"elapsed":time.monotonic()-started,"label_sha256":digest(a.labels)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","generation","labels","approval","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--split",choices=("discovery","confirmation"),required=True)
    parser.add_argument("--teacher-forced",action="store_true")
    command(parser.parse_args())
