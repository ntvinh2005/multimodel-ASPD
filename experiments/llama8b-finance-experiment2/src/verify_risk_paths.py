"""Read back exact risk-choice effects and signed finite paths independently."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest, read
from verify_trace import order, verify_output

OWNERS=("base","finance")


def source_output(c,mode):
    x=c["output"]
    if mode=="pre_choice_token":
        result={}
        for m in OWNERS:
            z=x[m]
            native=z["clean"][0][1]-z["clean"][1][1]
            ablated=z["ablated"][0][1]-z["ablated"][1][1]
            donor=z["replaced"][0][1]-z["replaced"][1][1]
            result[m]={"native":native,"ablated":ablated,"swapped":donor,
                       "margin_effect":native-ablated,"swap_effect":native-donor,
                       "native_logp":[q[0] for q in z["clean"]],
                       "ablated_logp":[q[0] for q in z["ablated"]],
                       "swapped_logp":[q[0] for q in z["replaced"]]}
        return result
    result={}
    for m in OWNERS:
        options=x[m]
        if len(options)!=1:
            raise ValueError("Risk scope must bind one frozen foil/correct contrast")
        arm=next(iter(options.values()))
        a=arm["ablation"]
        s=arm["replacement"]
        result[m]={"native":a["clean"][0][1]-a["clean"][1][1],
            "ablated":a["ablated"][0][1]-a["ablated"][1][1],"swapped":s["ablated"][0][1]-s["ablated"][1][1],
            "margin_effect":a["mean_margin_clean_minus_ablated"],"swap_effect":s["mean_margin_clean_minus_ablated"],
            "native_logp":[q[0] for q in a["clean"]],
            "ablated_logp":[q[0] for q in a["ablated"]],
            "swapped_logp":[q[0] for q in s["ablated"]]}
    return result


def verify_scope(v,spec):
    if (v["ids"]!=spec["ids"] or v["labels"]!=spec["labels"] or v["name"]!=spec["name"] or
        v["scope"]!=spec["scope"] or v["top_k"]!=20 or len(v["ids"])!=len(v["tokens"])):
        raise ValueError("Risk graph boundaries differ from the frozen prompt")
    k=len(v["ids"])
    seen=set()
    order_ranks=defaultdict(list)
    for edge in v["edges"]:
        a,b=tuple(edge["from"]),tuple(edge["to"])
        if not 0<=a[2]<=b[2]<k or not order(a)<order(b) or (a,b) in seen:
            raise ValueError("Invalid causal physical occurrence order")
        seen.add((a,b))
        for m in OWNERS:
            rank=edge["owners"][m]["rank"]
            if rank is not None:
                order_ranks[m,b].append((rank,abs(edge["owners"][m]["E"]),a))
    for r in order_ranks.values():
        if [i[0] for i in sorted(r,key=lambda w:(-w[1],w[2]))]!=list(range(1,len(r)+1)) or len(r)>20:
            raise ValueError("Owner-specific retained parent rank failed")
    stats=[]
    for bundle in v["causal"]:
        verify_output(bundle["output"])
        for key in ("receiver_outputs","matched_controls"):
            for item in bundle[key]:
                verify_output(item["output"])
        if "joint_ablation" in bundle:
            verify_output(bundle["joint_ablation"])
        n=bundle["root"]; coordinate=n[2]
        outlets=[{"from":e["from"],"to":e["to"],"owners":e["exact_total_dependency"]}
                 for e in v["edges"] if "exact_total_dependency" in e and n in (e["from"],e["to"])]
        stats.append({"node":n,"token":v["tokens"][coordinate],"owners":source_output(bundle,v["name"]),
                      "incident_total_effects":outlets,
                      "matched_controls":[{"node":c["root"],"owners":source_output(c,v["name"])}
                                          for c in bundle["matched_controls"]],
                      "receivers":[{"node":c["receiver"],"owners":source_output(c,v["name"])}
                                   for c in bundle["receiver_outputs"]]})
    return stats


def summarize(root):
    completed=read(root/"complete.json")
    identity=read(root/"identity.json")
    if completed["native_hashes_after"]!=identity["weights"] or read(root/"parity.json")["status"]!="PASS":
        raise ValueError("Native identities or parity check failed")
    original=read(root/"risk/cases.json")
    scopes=[]
    recurring=defaultdict(set)
    for task in original:
        for spec in task["views"]:
            p=root/"risk"/f'{task["id"]}-{spec["name"]}.json'
            if not p.exists():
                continue
            row=read(p);v=row["view"]
            if row["task"]!=task["id"] or row["contrast"]!=task["kind"]:
                raise ValueError("Risk case identity mismatch")
            roots=verify_scope(v,spec)
            if v["completion"]!="COMPLETE":
                continue
            finite=[e for e in v["edges"] if "exact_total_dependency" in e]
            for e in finite:
                recurring[v["name"],tuple(e["from"][:2]),tuple(e["to"][:2])].add(task["id"])
            scopes.append({"id":task["id"],"kind":task["kind"],"scope":v["name"],"roots":roots,
                "signed_edges":len(v["edges"]),"paired_finite_edges":len(finite),
                "choice_tokens":v["labels"]})
    totals=Counter()
    for r in scopes:
        totals["graph_scopes"]+=1
        totals["signed_edges"]+=r["signed_edges"]
        totals["paired_finite_edges"]+=r["paired_finite_edges"]
        totals["source_intervention_bundles"]+=len(r["roots"])
    return {"job":identity["job"],"receipt_sha256":digest(root/"complete.json"),
            "scopes":scopes,"totals":dict(totals),"unique_cases":len({r["id"] for r in scopes}),
            "uncompleted_scopes":2*len(original)-len(scopes),"risk_errors":completed["risk_errors"],
            "recurring_exact_edges":[{"scope":s,"source":a,"receiver":b,"cases":sorted(ids)}
                                      for (s,a,b),ids in sorted(recurring.items()) if len(ids)>1],
            "limit":"Local total dependencies and exact paired option effects. The bare-option contrast is not proof of a semantic representation."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    atomic_json(a.output,summarize(a.native))
