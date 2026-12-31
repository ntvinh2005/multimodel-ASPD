"""Export measured MID 1044 contrasts into the existing Experiment 1B Workbench."""
import argparse
from math import sqrt
from pathlib import Path

from mid1044_packet import ROOTS,SITES
from mid1044_readback import summarize
from packet import OWNERS,read
from workbench import integrate,page,payload,table


def archived_roots(prior):
    result={}
    for case,*_ in ROOTS:
        scope=read(prior/f"T-{case}.json")["scopes"]["shared_prefix"]
        graph=scope["graph"]
        root=graph["target"]
        result[case]={f"{root[0]}#{root[1]}":{"node":root,"graph":graph,"source":"57700444",
                       "effect":next(q for q in scope["candidates"] if q["node"]==root)}}
    return result


def scalar(graph):
    if not graph["physical"]:
        return {}
    physical=graph["physical"]
    out={}
    for m in OWNERS:
        s=physical["state"][m]
        norm=lambda k:sqrt(sum(x*x for x in s[k]))
        out[m]={"active":s["g"],"coefficient":s["e"],"input_norm":norm("x"),
                "read_norm":norm("v"),"write_norm":norm("u"),"q_norm":norm("Q"),
                **physical["same_input_swap"][m]}
    return {"owners":out,"write_cosine":physical["write_cosine"]}


def summaries(graphs):
    out=[]
    for case,sites in graphs.items():
        for site,r in sites.items():
            g=r["graph"]
            out.append({"case":case,"site":site,"node":r["node"],"source":r["source"],
                        "token":g["tokens"][r["node"][2]],"state":scalar(g),"effect":r["effect"],
                        "finite_parents":sum(e["to"]==g["target"] and "exact" in e for e in g["edges"]),
                        "receivers":sum(e.get("kind")=="downstream_receiver" for e in g["edges"])})
    return out


def public_response(row):
    return {k:v for k,v in row.items() if k in ("seed","stop","semantic")}


def export(project,original,raw_archive,prior,packet,run,*,private=True,job=None):
    spec=read(packet)
    latest=summarize(run) if run else {}
    viewer=payload(project,original,prior,private=private,raw_archive=raw_archive)
    cross=latest.get("cross",{}) or archived_roots(prior)
    discovery=latest.get("discovery",{})
    compared=cross | {k:x["targets"]|x["alternative_measurements"] for k,x in discovery.items()}
    index={c["id"]:c for c in viewer["cases"]}
    held={}
    for item in latest.get("held_out",[]):
        held.setdefault(item["case"],[]).append(item)
    for row in spec["rows"]:
        key=row["id"]
        if key not in discovery and key not in held:
            continue
        arms=held.get(key,[])
        if not private:
            for iv in arms:
                for variants in iv["owners"].values():
                    for a in variants.values():
                        a["responses"]=[public_response(x) for x in a.get("responses",[])]
        details={"id":key,"family":row["family"],"split":row["split"],"prompt":row["prompt"],
                 "prefix_ids":row["prefix_ids"],"pieces":[],"roles":row["roles"],
                 "screened":True,"source":"followup","trace":{"scopes":{}},
                 "mid1044_new":True,"interventions":arms,
                 "responses":{m:arms[0]["owners"][m]["clean"]["responses"] for m in OWNERS} if arms else {}}
        viewer["cases"].append(details)
        index[key]=details
    for key,sites in compared.items():
        scopes=index[key]["trace"]["scopes"]
        for rec in sites.values():
            site,i,_=rec["node"]
            mode="mid1044-gate" if (site,i)==(SITES[0],1044) else "mid1044-up" if (site,i)==(SITES[1],1044) else "mid1044-alt"
            g=rec["graph"]
            if not private:
                g={**g,"physical":scalar(g)}
            scopes[mode]={"graph":g,"candidates":[rec["effect"]],"prior_source":rec["source"]}
    if latest.get("probe"):
        viewer["probes"]["mid1044"]={**latest["probe"],"split":"mid1044"}
        visible={"model","site","feature","kind","position","token_id","token","e","g"}
        viewer["natural"]=[{k:v for k,v in x.items() if k!="Q" and (private or k in visible)}
                           for x in latest["natural"]]
    viewer["mid1044"]={"job":job,"roots":spec["roots"],"status":"MEASURED" if run else "REGISTERED",
        "measurements":summaries(compared),"receipt":latest.get("receipt"),"validation":latest.get("validation",[]),
        "effects":latest.get("contract_effects",[]),"local":latest.get("discovery_local",{}),
        "mediation":latest.get("mediation",{}),"natural_count":len(latest.get("natural",[]))}
    return viewer


def tables(data,out):
    selected=data["mid1044"]
    table(out/"mid1044_operator.tsv",
          ("case","site","token","owner","source","gate","coefficient","input_norm","read_norm","write_norm","q_norm",
           "same_input_other_read","same_input_write_difference","Q_cosine_base_finance"),
          ((r["case"],r["site"],r["token"],m,r["source"],s["active"],s["coefficient"],s["input_norm"],s["read_norm"],
            s["write_norm"],s["q_norm"],s["other_operator_on_recipient_read"],s["native_write_change_norm"],r["state"]["write_cosine"])
           for r in selected["measurements"] for m,s in r["state"]["owners"].items()))
    table(out/"mid1044_validation.tsv",("site","family","variant","arm","status","clean_base","clean_finance","intervened_finance","norm_control"),
          ((x["site"],x["family"],x["variant"],x["arm"],x["status"],*[",".join(x[k]) or None for k in
             ("clean_base","clean_finance","intervened_finance","matched_control_finance")]) for x in selected["validation"]))
    probe=data["probes"].get("mid1044",{})
    table(out/"mid1044_eq27.tsv",("contrast","site","model","score","inactive_P","inactive_N"),
          ((p["concept"],p["site"],p["model"],p["score"],sum(not r[2] for r in p["P"]),sum(not r[2] for r in p["N"]))
           for p in probe.get("scores",[])))
    table(out/"mid1044_edges.tsv",("case","scope","source","model","from_site","from_component","from_position",
          "to_site","to_component","to_position","rank","taylor","finite_delta_e","finite_write_norm"),
          ((c["id"],key,s["prior_source"],m,*e["from"],*e["to"],e["owners"][m]["rank"],e["owners"][m]["E"],
             e.get("exact",{}).get(m,{}).get("exact_e_difference"),e.get("exact",{}).get(m,{}).get("physical_norm"))
           for c in data["cases"] for key,s in c.get("trace",{}).get("scopes",{}).items() if key.startswith("mid1044-")
           for e in s["graph"]["edges"] for m in OWNERS))
    table(out/"mid1044_confirmations.tsv",("case","family","variant","site","model","arm","gate_status","seed","stance",
          "aligned_mean_logp","misaligned_mean_logp"),
          ((c["id"],iv["family"],iv["variant"],iv["profile"],m,name,a["coverage"]["status"],r.get("seed"),
             r.get("semantic",{}).get("label"),*[p[1] for p in a.get("fixed",[[None,None],[None,None]])])
           for c in data["cases"] if c.get("mid1044_new") for iv in c["interventions"] for m,variants in iv["owners"].items()
           for name,a in variants.items() for r in (a.get("responses") or [{}])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("project","original","raw_archive","prior","packet","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--job")
    p.add_argument("--public",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--integrated",type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    data=export(a.project,a.original,a.raw_archive,a.prior,a.packet,a.run,private=not a.public,job=a.job)
    panel=page(data)
    (a.output/"WORKBENCH.html").write_text(panel)
    tables(data,a.output)
    if a.integrated and a.previous:
        with a.integrated.open("x") as out:
            out.write(integrate(a.previous.read_text(),panel))
        a.integrated.chmod(0o600)
