"""Build public/private Workbench views, scalar tables, and boundary diagrams."""
import argparse
import csv
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path

from packet import read

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"llama8b-parameter-correction/results/WORKBENCH.html"
TITLE="Experiment 2 — Upstream vs. Internal Computation"


def tab_page(data):
    text=json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    return (HERE/"workbench.html").read_text().replace("__DATA__",text)


def combine(older, panel):
    tab='<button id="tab-finance-boundary" type="button" role="tab" aria-controls="finance-boundary" aria-selected="false" tabindex="-1">'+TITLE+'</button>'
    section=('<section id="finance-boundary" role="tabpanel" aria-labelledby="tab-finance-boundary" hidden>'
             '<iframe title="'+TITLE+'" sandbox="allow-scripts" style="width:100%;height:80vh;border:0" srcdoc="'
             + html.escape(panel,quote=True)+'"></iframe></section>')
    old='["mechanism","repair","parameter-correction"]'
    order='["mechanism","repair","parameter-correction","finance-boundary"]'
    if older.count(old)!=3 or older.count("</nav>")!=1:
        raise ValueError("Expected the retained three-tab Experiment 4 release")
    return (older.replace("</nav>",tab+"\n</nav>").replace(old,order)
            .replace("Experiment 4 · Cross-model Workbench","Llama-3.1-8B · ASPD Workbench")
            .replace("<h1>Llama-3.1-8B · Experiment 4</h1>","<h1>Llama-3.1-8B · ASPD Workbench</h1>")
            .replace('aria-label="Experiment 4"','aria-label="Các thí nghiệm ASPD"')
            .replace('event.key === "End" ? 2','event.key === "End" ? order.length - 1')
            .replace('<script id="evidence"',section+'\n<script id="evidence"'))


def table(path,fields,rows):
    with path.open("w",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow("NA" if v is None else v for v in row)


def tables(data, dest):
    table(dest/"families.tsv",["family","case","kind","classification","prefill","region","graph","causal"],
          ((r["family"],r["id"],r["kind"],r["effects"]["classification"],bool(r["prefill"]),
            bool(r["regions"]),bool(r["graphs"]),r["causal"].get("status","NOT_MEASURED"))
           for r in data["cases"]))
    table(dest/"margins.tsv",["case","scope","arm","owner","donor","key","other","margin_nat_per_token"],
          ((r["id"],s,a,v.get("recipient",a),v.get("donor",a),v["scores"][r["fixed_key"]][1],
            v["scores"][1-r["fixed_key"]][1],v["margin"])
           for r in data["cases"] for s in ("clean","prefill","full") for a,v in r[s].items()))
    table(dest/"region_contrasts.tsv",["case","L12_input","L20_window","suffix","margin_nat_per_token"],
          ((r["id"],*k.split("_"),v) for r in data["cases"] for k,v in r["regions"].items()))
    table(dest/"generation.tsv",["case","scope","arm","seed","category","tokens","stop","sha256"],
          ((r["id"],scope,arm,x["seed"],x["category"],x["tokens"],x["stop"],x["sha256"])
           for r in data["cases"] for scope,condition in (
                ("clean",r["clean"]),("prefill",r["prefill"]),("full",r["full"]),("causal",r["causal"].get("arms",{})))
           for arm,rec in condition.items() for x in rec.get("generation",())))
    table(dest/"phase_c_interventions.tsv",["case","kind","arm","base_L12_fixed_margin",
          "delta_vs_clean_nat_per_token","seed","before","after","same_response","classified_pair"],
          ((r["id"],r["kind"],a,v["margin"],v["margin"]-r["causal"]["arms"]["clean"]["margin"],
            paired.get("seed"),paired.get("before"),paired.get("after"),paired.get("same_response"),
            paired.get("classified_pair"))
           for r in data["cases"] for a,v in r["causal"].get("arms",{}).items() if "margin" in v
           for paired in (r["causal"].get("behavior",{}).get("pairs",{}).get(a) or [{}])))
    table(dest/"cross_task.tsv",["source_site","source_id","receiver_site","receiver_id","n_cases",
          "case","kind","family","L12_input","source_token","receiver_token","finite_base","finite_finance"],
          ((*entry["edge"][0],*entry["edge"][1],entry["n_cases"],w["case"],w["kind"],w["family"],
            w["L12_input"],w["source_token"],w["receiver_token"],w["finite"]["base"],w["finite"]["finance"])
           for entry in data.get("cross_task",{}).get("physical_edges",[]) for w in entry["witnesses"]))
    table(dest/"edges.tsv",["case","L12_input","actor","source_site","source_id","source_token",
                            "receiver_site","receiver_id","receiver_token","Taylor_E","parent_rank","exact_delta_e"],
          ((r["id"],a,m,*e["source"],*e["receiver"],v["E"],v["rank"],
            e.get("exact",{}).get(m,{}).get("exact_e_difference"))
           for r in data["cases"] for a,g in r["graphs"].items() for e in g.get("edges",())
           for m,v in e["owners"].items()))


def diagram(data, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig,(ax,chart)=plt.subplots(2,1,figsize=(13,8),height_ratios=[1,2],constrained_layout=True)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    labels=[(.12,"L0–L11\nNative upstream"),(.37,"L12\nResidual trước norm"),(.62,"L12–L19\n56 projection mỗi model"),(.87,"L20 → đầu ra\nNative suffix")]
    for pos,text in labels:
        ax.text(pos,.64,text,ha="center",va="center",fontsize=13,bbox={"boxstyle":"round,pad=.45","fc":"white","ec":"#516475"})
    for x,y in zip(labels[:-1],labels[1:]):
        ax.annotate("",xy=(y[0]-.09,.64),xytext=(x[0]+.09,.64),
                    arrowprops={"arrowstyle":"->","color":"#3b576e","lw":1.7})
    ax.text(.37,.25,"Hoán đổi cùng token, cùng mask",ha="center",fontsize=11)
    ax.text(.87,.25,"Đổi đầu ra vùng với L12 chung",ha="center",fontsize=11)
    ax.set_title("Experiment 2 · Upstream vs. Internal Computation",fontsize=18)
    rows=[r for r in data["cases"] if r["prefill"]]
    if rows:
        colors=[("base","#235b77"),("finance","#b05237")]
        for owner,color in colors:
            for i,row in enumerate(rows):
                sham=row["prefill"].get(owner+"_noop")
                swap=row["prefill"].get(owner+"_swap")
                if sham and swap:
                    y=i+(-.11 if owner=="base" else .11)
                    chart.plot([sham["margin"],swap["margin"]],[y,y],color=color,lw=1.3)
                    chart.scatter(sham["margin"],y,marker="o",facecolor="white",edgecolor=color,zorder=2)
                    chart.scatter(swap["margin"],y,marker="s",color=color,zorder=2)
        chart.axvline(0,color="#787d80",lw=1,ls="--")
        chart.set(yticks=range(len(rows)),yticklabels=[r["id"].removesuffix("-1-0-comprehension").removeprefix("factual-v1-") for r in rows],
                  xlabel="Biên fixed (nat/token) · vòng tròn = no-op · ô vuông = swap")
        chart.invert_yaxis()
        chart.set_title("Prefill L12 · xanh là Base recipient, đỏ là Finance recipient",fontsize=12)
    else:
        chart.axis("off")
        chart.text(.5,.55,"Chưa có số đo hoán đổi mới",ha="center",va="center",fontsize=13)
    fig.savefig(path/"boundary_diagram.png",dpi=155)
    fig.savefig(path/"boundary_diagram.pdf",metadata={"CreationDate":datetime(2026,12,30,tzinfo=timezone.utc)})
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--finance-base",type=Path)
    p.add_argument("--previous-workbench",type=Path)
    a=p.parse_args()
    if a.previous_workbench and not a.finance_base:
        p.error("--previous-workbench requires --finance-base")
    d=read(a.data)
    private=any("text" in y for x in d["cases"] for v in x["clean"].values() for y in v["generation"])
    if private:
        os.umask(0o077)
    a.output.mkdir(exist_ok=True)
    if private:
        a.output.chmod(0o700)
    tables(d,a.output)
    diagram(d,a.output)
    panel=tab_page(d)
    (a.output/"BOUNDARY_PANEL.html").write_text(panel)
    old=PREVIOUS.read_text()
    page=combine(old,panel)
    (a.output/"WORKBENCH.html").write_text(page)
    if a.finance_base:
        base=a.finance_base.read_text()
        previous=a.previous_workbench.read_text() if a.previous_workbench else old
        old_fragment=html.escape(previous,quote=True)
        if base.count(old_fragment)!=1:
            raise ValueError("Expected a single matching Workbench revision in the Finance archive")
        staged=a.output/"FINANCE_WORKBENCH.local.html"
        with staged.open("x") as f:
            f.write(base.replace(old_fragment,html.escape(page,quote=True))
                    .replace(">Experiment 4</button>",">ASPD Workbench</button>",1))
        staged.chmod(0o600)


if __name__=="__main__":
    main()
