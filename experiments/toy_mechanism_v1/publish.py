"""Export role decisions, directed edges and compact cross-model comparisons."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from experiments.toy_shared_v1.export import archive_json, digest

from .run import MODELS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

ROLES = ("carry_detection", "transit_detection", "receiver_combination",
         "native_receiver", "attention_localization", "intermediate", "relay_combination")


def stable_edge(edge, seed):
    values = np.asarray(edge["finite"])
    if not len(values):
        return {}
    rng = np.random.default_rng(seed)
    interval = np.quantile(rng.choice(values,(4000,len(values))).mean(1),[.025,.975])
    exact = float(values.mean())
    first = float(np.mean(edge["first_order"]))
    return dict(source=edge["source"],target=edge["target"], first_order=first, finite=exact,
                finite_ci95=interval.tolist(), supported=bool(interval[0]>0 or interval[1]<0),
                active_count=int(np.count_nonzero(values)), sign_agreement=bool(np.sign(first)==np.sign(exact)))


def compact_row(row):
    confirmed = {k:all(v[k] for v in row["roles"].values()) for k in ROLES}
    per_off = {}
    for off, state in row["roles"].items():
        per_off[off] = {k:state[k] for k in ROLES} | {
            "natural":state["native_metrics"],
            "carry":state["carry_effects"],
            "checks":{title:[name for name,val in state[title].items() if val["ci95"][0] <= 0]
                      for title in ("transit_criteria","native_criteria")},
            "transit_by_operand":state["transit_by_operand"],
            "cells":[{k:v for k,v in r.items() if k in
                ("source","off_source","transit","rev_transit","transit_sham","transit_gate",
                 "intersection","receiver_block","receiver_replay","relay_block","relay_replay",
                 "receiver_group_interaction","attention_output_intersection","attention_receiver_block",
                 "mid_block","mid_replay","native_intersection","exact_factorial_accuracy")
                or k.startswith("singleton_")} for r in state["cells"]],
            "combination_unmet":[[k for k,v in signs.items() if v["ci95"][0]<=0]
                                 for signs in state["combination_criteria"]],
        }
    edges = {role:[stable_edge(edge,89033 + i) for i,edge in enumerate(probes)] for role,probes in row["finite"].items()}
    return dict(model=row["model"],digit=row["digit"], group=row["group"],roles=confirmed,
                evidence=per_off,operators=row["operator_receipts"],edges=edges)


def collect(result, followup=None, dependencies=None, operand=None, specificity=None):
    followup_data = followup or {"rows":[]}
    parent_rows = (dependencies or {"rows":[]})["rows"]
    mediation = (operand or {"rows":[]})
    mediation_rows = mediation["rows"]
    narrower = (specificity or {"rows":[]})["rows"]
    by_model = []
    for m in MODELS:
        rows = [compact_row(row) for row in (*result["rows"],*narrower) if row["model"] == m]
        plan = result["plans"][str(m)]
        by_role = {role:[r["digit"] for r in rows if r["group"]=="local" and r["roles"][role]] for role in ROLES}
        collective = [r["digit"] for r in rows if r["group"]=="collective" and r["roles"]["transit_detection"]]
        prefix = [dict(off=v["off"],digit=v["digit"],supported=v["validated"],estimates=v["estimates"],
                       bounds=v["bounds"],operators=v["operators"], routing=v.get("routing"),
                       routing_edges=v.get("routing_edges",[]),
                       edges=[stable_edge(e,63198+i) for i,e in enumerate(v["operand_to_A"]+v["prefix_to_receiver"])])
                  for v in followup_data["rows"] if v["model"]==m]
        for row in rows:
            if row["group"] != "local":
                continue
            support = next((v for v in mediation_rows if v["model"]==m and v["digit"]==row["digit"]), None)
            if support:
                choices = mediation["plans"][str(row["digit"])]
                row["operand_mediation"] = {"roles":support["roles"],**choices}
            row["edges"]["verified_key_to_receiver"] = [
                {**e,"off_sum":p["off"]} for p in prefix if p["digit"]==row["digit"] for e in p["routing_edges"]
                if e["state"]=="c0s9"
            ][:2]
            row["edges"]["transit_operand_parents"] = [
                {**stable_edge({**edge,**edge["states"]["c0s9"]},64033+i),"state":"c0s9"}
                for p in parent_rows if p["model"]==m and p["digit"]==row["digit"]
                for i,edge in enumerate(p["edges"])
            ]
        # Coverage of a fully connected circuit requires all intermediate
        # assignments and the output computation in the same perturbation.
        complete = [
            row["digit"] for row in rows if row["group"] == "local"
            and all(row["roles"][k] for k in ("carry_detection","transit_detection","receiver_combination","relay_combination"))
            and any(row["roles"][k] for k in ("attention_localization","intermediate"))
            and all(any(e["supported"] for e in row["edges"][name]) for name in
                    ("carry_to_receiver","receiver_to_relay"))
            and (any(e["supported"] for e in row["edges"]["transit_to_receiver"])
                 or any(e["supported"] for p in prefix if p["digit"]==row["digit"] for e in p["routing_edges"]))
            and sum(p["digit"] == row["digit"] and bool((p.get("routing") or {}).get("passed"))
                    and all(v["mean"] >= .95 for bit in p["routing"]["estimates"].values()
                            for k,v in bit["effects"].items() if k.startswith("exact_digit_"))
                    for p in prefix) == 2
        ]
        by_model.append(dict(model=m, by_role=by_role, collective=collective, complete=complete,rows=rows,
                             relay_basis=plan["archived_basis"],prefix=prefix,
                             tested_key_only=[r["digit"] for r in rows if r["group"]=="key_only"],
                             key_only=[r["digit"] for r in rows if r["group"]=="key_only" and r["roles"]["transit_detection"]]))
    coverage = {k:dict(any=[m["model"] for m in by_model if m["by_role"][k]],
                       all=[m["model"] for m in by_model if len(set(m["by_role"][k]))==4]) for k in ROLES}
    coverage["collective"] = dict(any=[m["model"] for m in by_model if m["collective"]],
                                  all=[m["model"] for m in by_model if len(set(m["collective"]))==4])
    coverage["complete"] = dict(any=[m["model"] for m in by_model if m["complete"]],
                                all=[m["model"] for m in by_model if len(set(m["complete"]))==4])
    coverage["prefix"] = dict(
        any=[m["model"] for m in by_model if any(p["supported"] for p in m["prefix"])],
        all=[m["model"] for m in by_model if len(m["prefix"])==8 and all(p["supported"] for p in m["prefix"])])
    coverage["routing_repeated"] = dict(
        any=[m["model"] for m in by_model if any(p.get("routing",{}).get("passed") for p in m["prefix"] if p.get("routing"))],
        all=[m["model"] for m in by_model if len(m["prefix"])==8
             and all(p.get("routing") and p["routing"]["passed"] for p in m["prefix"])])
    return dict(checkpoint_sha256=result["manifest"]["checkpoint_sha256"],
                seed=2, tuples_per_digit=result["manifest"]["tuples_per_digit"],models=by_model,coverage=coverage)


def csvs(root, summary, data):
    with (root / "localization.csv").open("w", newline="") as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(["model", *ROLES, "collective", "connected"])
        for m in summary["models"]:
            w.writerow([m["model"],*(",".join(map(str,m["by_role"][k])) for k in ROLES),
                        ",".join(map(str,m["collective"])),",".join(map(str,m["complete"]))])
    with (root / "operators.csv").open("w", newline="") as stream:
        fields = ("model","digit","proposal","role","layer","matrix","component","token",
                  "active_rate","input_rms","coefficient_rms","write_delta_rms","role_supported_both_off_states")
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        mapped = dict(carry="carry_detection",transit="transit_detection",receiver="receiver_combination",
                      relay="relay_combination",intermediate="intermediate")
        for model in summary["models"]:
            for row in model["rows"]:
                for name, operators in row["operators"].items():
                    for node in operators:
                        w.writerow({**node,"digit":row["digit"],"proposal":row["group"],"role":name,
                                    "role_supported_both_off_states":row["roles"][mapped[name]]})
            for row in model["prefix"]:
                for node in row["operators"]:
                    w.writerow({**node,"digit":row["digit"],"proposal":"prefix","role":"prefix_read",
                                "role_supported_both_off_states":all(x["supported"] for x in model["prefix"]
                                                                     if x["digit"]==row["digit"])})
    with (root / "finite_edges.csv").open("w", newline="") as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(["model","digit","proposal","role","source","target","first_order","finite",
                    "ci95_low","ci95_high","supported","nonzero_samples"])
        for model in summary["models"]:
            for row in model["rows"]:
                for role, edges in row["edges"].items():
                    for edge in edges:
                        w.writerow([model["model"],row["digit"],row["group"],role,edge["source"],edge["target"],
                                    edge["first_order"],edge["finite"],*edge["finite_ci95"],edge["supported"],
                                    edge["active_count"]])
    with (root / "causal_effects.csv").open("w", newline="") as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(["model","transit_digit","proposal","off_sum","carry","contrast","mean","ci95_low","ci95_high"])
        for r in data["rows"]:
            for off,e in r["roles"].items():
                prefix = [r["model"],r["digit"],r["group"],off]
                for bit,cell in enumerate(e["cells"]):
                    for k,v in cell.items():
                        if k == "exact_factorial_accuracy":
                            for label,score in v.items():
                                w.writerow([*prefix,bit,"accuracy"+label,score["mean"],*score["ci95"]])
                        else:
                            w.writerow([*prefix,bit,k,v["mean"],*v["ci95"]])
                for k,v in e["native_metrics"].items():
                    w.writerow([*prefix,"paired",k,v["mean"],*v["ci95"]])


def prefix_csv(path, prefix):
    with path.open("w",newline="") as handle:
        writer = csv.writer(handle,lineterminator="\n")
        writer.writerow(["model","transit_digit","off_sum","test","carry","quantity","mean","ci95_low","ci95_high"])
        for row in prefix["rows"]:
            k = [row["model"],row["digit"],row["off"]]
            for name,value in row["estimates"].items():
                writer.writerow([*k,"prefix","paired",name,value["mean"],*value["ci95"]])
            for state,evidence in row.get("routing",{}).get("estimates",{}).items():
                for name,value in evidence["effects"].items():
                    writer.writerow([*k,"routing",state,name,value["mean"],*value["ci95"]])


def connected_diagram(pdf, data):
    model = next(m for m in data["models"] if m["model"]==4)
    r = next(r for r in model["rows"] if r["digit"]==5 and r["group"]=="local")
    if 5 not in model["complete"]:
        return
    fig, ax = plt.subplots(figsize=(13.5,7))
    ax.axis("off")
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)

    def box(x,y,width,title,detail,held=True):
        color = "#e7f3ed" if held else "#f8f8f7"
        patch = FancyBboxPatch((x,y),width,.12,boxstyle="round,pad=.008",
                               facecolor=color,edgecolor="#6f9086" if held else "#9a9fa1",
                               linestyle="-" if held else "--",linewidth=1.3)
        ax.add_patch(patch)
        ax.text(x+.012,y+.085,title,fontsize=10.3,weight="bold",va="center")
        ax.text(x+.012,y+.039,detail,fontsize=8.5,va="center")

    def arrow(a,b,held=True):
        ax.annotate("",b,a,arrowprops=dict(arrowstyle="->",color="#406e64" if held else "#8a9296",
                                          linestyle="-" if held else "--",lw=1.6))

    role = r.get("operand_mediation")
    early = bool(role and all(v["confirmed"] for v in role["roles"].values()))
    ax.text(.04,.93,"M4 digit 5 · connected conditional carry subcircuit",fontsize=19,weight="bold")
    ax.text(.04,.87,"Seed 2. Transit digits 2–4 stay at sum nine. The overflow query is token 12.",fontsize=11)
    box(.045,.66,.25,"Earlier D5 routing key","Layer 1 key c182 at token 0",early)
    box(.39,.66,.28,"Transit branch at E5","Layer 2 keys c942, c680, c731, c348, c141",True)
    arrow((.306,.72),(.379,.72),early)
    box(.045,.43,.25,"Carry value branch at E1","11 nominated layer-2 value operators",True)
    box(.39,.43,.28,"Interaction in native attention","Independent key and value edits enter layer 2",True)
    arrow((.305,.49),(.38,.49))
    arrow((.53,.65),(.53,.56))
    box(.72,.43,.24,"Attention output receiver","L2 outputs 702, 755, 139, 693, 370, 918",True)
    arrow((.68,.49),(.71,.49))
    box(.72,.22,.24,"Downstream MLP relay","Layer-2 up/gate coalition at the query",True)
    arrow((.84,.42),(.84,.35))
    ax.text(.84,.147,"Overflow digit 0 or 1",fontsize=10,weight="bold",ha="center")
    arrow((.84,.21),(.84,.17))
    ax.text(.045,.303,"Unresolved computation",fontsize=11,weight="bold",color="#5b6d72")
    ax.text(.045,.271,"Comparison and routing are supported at this digit.\n"
            "Individual equality computation and full four-position mediation\nremain incomplete.",fontsize=10,va="top")
    ax.text(.045,.055,"Solid connectors mark supported directed effects. The earlier operand-key role also has a finite coefficient trace.",
            fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def diagrams(path, summary):
    with PdfPages(path) as pdf:
        connected_diagram(pdf,summary)
        for model in summary["models"]:
            fig, axes = plt.subplots(2,2,figsize=(15,10))
            fig.suptitle(f"Seed 2 · M{model['model']} · carry localization",fontsize=18)
            for row, ax in zip([r for r in model["rows"] if r["group"]=="local"],axes.flat,strict=False):
                ax.axis("off")
                ax.set_xlim(0,1)
                ax.set_ylim(0,1)
                ax.set_title(f"Transit digit {row['digit']}",loc="left",fontsize=13)
                groups = (("Source operand channel","carry","carry_detection"),
                          ("Transit-condition channel","transit","transit_detection"),
                          ("Earlier query proposal","intermediate","intermediate"),
                          ("Attention receiver","receiver","native_receiver"),
                          ("MLP relay","relay","relay_combination"))
                for i,(label,key,decision) in enumerate(groups):
                    y = .89-.177*i
                    values = row["operators"][key]
                    passed = row["roles"][decision]
                    color = "#e6f5ed" if passed else "#f4f5f6"
                    edge = "#56846e" if passed else "#a3aeb1"
                    style = "-" if passed else "--"
                    block = FancyBboxPatch((.02,y-.102),.88,.135,boxstyle="round,pad=.01",
                                           facecolor=color,edgecolor=edge,linestyle=style)
                    ax.add_patch(block)
                    detail = "causally supported" if passed else ("candidate role" if values else "unresolved")
                    ax.text(.037,y+.013,f"{label} · {detail}",fontsize=8.9,weight="bold")
                    names = [f"L{n['layer']+1} {n['matrix'].removesuffix('_proj')} c{n['component']} @ {n['token']}" for n in values]
                    for k,start in enumerate(range(0,len(names),6)):
                        ax.text(.038,y-.012-.023*k," · ".join(names[start:start+6]),fontsize=6.3)
                for y, ey, group, offset in ((.86,.36,"carry_to_receiver",.94),
                                             (.68,.35,"transit_to_receiver",.965),
                                             (.49,.36,"intermediate_to_receiver",.93),
                                             (.34,.16,"receiver_to_relay",.94)):
                    edges = row["edges"][group]
                    if group == "transit_to_receiver":
                        edges = [*edges,*row["edges"].get("verified_key_to_receiver",[])]
                    if not edges:
                        continue
                    verified = any(e["supported"] for e in edges)
                    ax.annotate("", (.915,ey),(.915,y),arrowprops=dict(
                        arrowstyle="->", connectionstyle=f"angle,angleA={45+150*(offset-.92)},angleB=180,rad=3",
                        color="#426d66" if verified else "#a6aeb1",linestyle="-" if verified else ":",lw=1.2))
                ax.text(.025,.006,"Solid edges indicate nonzero finite coefficient changes. Dashed nodes are hypotheses.",fontsize=7.2)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("discovery","confirmation","out","dashboard"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--prefix",type=Path)
    p.add_argument("--parents",type=Path)
    p.add_argument("--operand",type=Path)
    p.add_argument("--specificity",type=Path)
    args = p.parse_args()
    data = json.loads((args.confirmation/"result.json").read_text())
    assert not data["manifest"]["smoke"]
    assert digest(args.discovery/"plan.json") == data["manifest"]["plan_sha256"]
    assert digest(args.confirmation/"inputs.json") == data["manifest"]["inputs_sha256"]
    assert set(data["plans"]) == set(map(str, MODELS))
    for row in data["rows"]:
        assert digest(args.confirmation/row["raw_file"]) == row["raw_sha256"]
    args.out.mkdir(parents=True,exist_ok=False)
    for stage in ("discovery","confirmation"):
        archive_json(getattr(args,stage),args.out/stage)
    prefix = None
    if args.prefix:
        prefix = json.loads((args.prefix/"result.json").read_text())
        assert not prefix["manifest"]["smoke"]
        assert digest(args.prefix/"plan.json") == prefix["manifest"]["plan_sha256"]
        assert digest(args.prefix/"inputs.json") == prefix["manifest"]["inputs_sha256"]
        for row in prefix["rows"]:
            path = args.prefix/row["raw_file"]
            assert digest(path) == row["raw_sha256"]
            case = json.loads(path.read_text())
            row["routing_edges"] = [{**stable_edge(e,91250+i),"state":e["state"]} for i,e in
                                    enumerate(case["routing_raw"].get("finite",[]))]
        archive_json(args.prefix,args.out/"prefix")
        prefix_csv(args.out/"prefix_effects.csv",prefix)
    dependency = None
    if args.parents:
        dependency = json.loads(args.parents.read_text())
        assert prefix is not None and dependency["manifest"]["heldout_inputs_sha256"] == prefix["manifest"]["inputs_sha256"]
        (args.out/"transit_operand_parents.json").write_bytes(args.parents.read_bytes())
    mediation = None
    if args.operand:
        mediation = json.loads((args.operand/"result.json").read_text())
        assert not mediation["manifest"]["smoke"]
        assert digest(args.operand/"plan.json") == mediation["manifest"]["plan_sha256"]
        assert digest(args.operand/"inputs.json") == mediation["manifest"]["inputs_sha256"]
        for row in mediation["rows"]:
            assert digest(args.operand/row["raw_file"]) == row["raw_sha256"]
        archive_json(args.operand,args.out/"operand")
    specificity = None
    if args.specificity:
        specificity = json.loads((args.specificity/"result.json").read_text())
        assert not specificity["manifest"]["smoke"]
        assert digest(args.specificity/"plan.json") == specificity["manifest"]["plan_sha256"]
        assert digest(args.specificity/"inputs.json") == specificity["manifest"]["inputs_sha256"]
        for row in specificity["rows"]:
            assert digest(args.specificity/row["raw_file"]) == row["raw_sha256"]
        archive_json(args.specificity,args.out/"specificity")
    summary = collect(data,prefix,dependency,mediation,specificity)
    args.dashboard.write_text(json.dumps(summary,separators=(",",":"))+"\n")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    effects = {**data,"rows":[*data["rows"],*(specificity or {"rows":[]})["rows"]]}
    csvs(args.out,summary,effects)
    diagrams(args.out/"mechanism_graphs.pdf",summary)


if __name__ == "__main__":
    main()
