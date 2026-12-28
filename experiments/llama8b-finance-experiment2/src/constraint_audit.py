"""Audit the terminal advisory graphs and exact intervention coverage by family."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from aspd.multimodel.llama_four.settings import atomic_json
from freeze_tasks import digest, read

OWNERS = ("base", "finance")


def role_at(case,t):
    return [x["concept"] for x in case["spans"] if t in x["positions"]]


def margin(receipt):
    return receipt[0][1]-receipt[1][1]


def values(output):
    rows={}
    for owner, scores in output.items():
        if "label_ids" in scores:
            native,edited,swap=(scores[k] for k in ("clean","ablated","replaced"))
        else:
            arm=next(iter(scores.values()))
            native,edited,swap=arm["ablation"]["clean"],arm["ablation"]["ablated"],arm["replacement"]["ablated"]
        rows[owner]={"native":margin(native),"ablated":margin(edited),"restored":margin(swap)}
    return rows


def audit(verified_path, plan_path, end_path):
    d,plan,end=map(read,(verified_path,plan_path,end_path))
    if (d["status"]!="TERMINAL" or end["job"]!=d["job"] or d["job"]!="57264697" or
        d["packet_sha256"]!=digest(plan_path) or end["packet_sha256"]!=digest(plan_path) or
        end["native_hashes"]!=plan["weight_hashes"]):
        raise ValueError("Advisory provenance changed")
    for group in ("archived","content"):
        expected={c["id"] for c in plan[group]}
        actual={g["case"]["id"] for g in d["graphs"] if g["group"]==group}
        if expected!=actual or expected!={x["case"] for x in end["completion"][group] if x["status"]=="COMPLETE"}:
            raise ValueError(f"Incomplete verified coverage in {group}")
    families=defaultdict(lambda:{"coverage":Counter(),"roots":[]})
    paths=defaultdict(list)
    for r in d["graphs"]:
        c,v=r["case"],r["view"]
        group,family=r["group"],c["family"]
        data=families[family]
        data["coverage"][group]+=1
        data["coverage"][group+"_signed_edges"]+=len(v["edges"])
        data["coverage"][group+"_roots"]+=len(v["causal"])
        data["coverage"][group+"_control_bundles"]+=sum(len(x["matched_controls"]) for x in v["causal"])
        for x in v["causal"]:
            n=x["root"]
            t=n[2]
            role=role_at(c,t)
            if group=="content" and role:
                data["roots"].append({"case":c["task_id"],"source":n,"token":v["tokens"][t],
                    "roles":role,"owners":values(x["output"]),"continuations":c["continuations"]})
        for e in v["edges"]:
            if "exact_total_dependency" not in e:
                continue
            data["coverage"][group+"_exact_edges"]+=1
            a,b=e["from"],e["to"]
            if group=="content" and role_at(c,a[2]) and role_at(c,b[2]):
                paths[tuple(a[:2]),tuple(b[:2])].append({
                    "family":family,"case":c["task_id"],"source":a,"receiver":b,
                    "source_roles":role_at(c,a[2]),"receiver_roles":role_at(c,b[2]),
                    "tokens":[v["tokens"][a[2]],v["tokens"][b[2]]],
                    "scores":e["owners"],"finite":e["exact_total_dependency"]})
    result={}
    for family,d0 in sorted(families.items()):
        roots=sorted(d0["roots"],key=lambda x:-abs(x["owners"]["finance"]["ablated"]-x["owners"]["finance"]["native"]))
        constraint=[r for r in roots if "risk_or_constraint" in r["roles"]]
        result[family]={"coverage":d0["coverage"],"tested_cue_roots":len(roots),"strongest_cue":roots[0] if roots else None,
                        "strongest_constraint_span":constraint[0] if constraint else None,
                        "semantic_status":"LOCAL_EXACT_EFFECT_ROLE_UNRESOLVED"}
    repeated=[{"source":list(a),"receiver":list(b),"families":sorted({r["family"] for r in rows}),"occurrences":rows}
              for (a,b),rows in sorted(paths.items()) if len({r["family"] for r in rows})>1]
    return {"status":"ARCHIVE_AUDITED","job":end["job"],"native_hashes":end["native_hashes"],
            "archive_sha256":digest(verified_path),"terminal_sha256":digest(end_path),"families":result,
            "paired_physical_edges":len(paths),"recurring_exact_physical_edges":repeated,
            "interpretation":"Physical endpoint matches are tested dependencies with possible lexical or task confounds. Semantic correspondence requires a matched confirmation."}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("readback","packet","terminal","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    atomic_json(a.output,audit(a.readback,a.packet,a.terminal))
