"""Render paired scalar circuit figures and the boundary of the shared-mechanism claim."""
import argparse
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from workbench import archive
from readback import collect
from packet import read

COLORS = {"base":"#255578", "finance":"#8b482b"}
LABELS = {"base":"Base", "finance":"Risky Finance"}


def site(n):
    bits = n[0].split(".")
    return f"L{bits[2]} {bits[-1].removesuffix('_proj').upper()} {n[1]} @{n[2]}"


def draw(graph, title, output):
    nodes = {}
    for edge in graph["edges"]:
        for row in (edge["from"], edge["to"]):
            node = tuple(row)
            layer = int(node[0].split(".")[2])
            nodes.setdefault(layer, set()).add(node)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), layout="constrained")
    xy = {}
    for layer, items in sorted(nodes.items()):
        for i, n in enumerate(sorted(items)):
            xy[n] = (layer, -i)
    for ax,(owner, label) in zip(axes,LABELS.items(),strict=True):
        for e in graph["edges"]:
            a,b=xy[tuple(e["from"])],xy[tuple(e["to"])]
            fin=e.get("exact",{}).get(owner,{}).get("exact_e_difference")
            score=e["owners"][owner]["E"]
            if fin is None and score is None:
                continue
            color = "#bcc7cd" if fin is None else "#177284" if fin >= 0 else "#bb593b"
            arc=.24 if a[0]==b[0] else 0
            ax.add_patch(FancyArrowPatch(a,b,color=color,alpha=.78,arrowstyle="-|>",linewidth=1.5,
                                         mutation_scale=10,connectionstyle=f"arc3,rad={arc}",shrinkA=14,shrinkB=14))
        for n,(x,y) in xy.items():
            token=graph["tokens"][n[2]].strip()
            ax.scatter([x],[y],s=50,color=COLORS[owner],zorder=3)
            ax.text(x,y+.18,site(n),fontsize=8.5,ha="center",color="#203649",zorder=4)
            ax.text(x,y-.29,repr(token),fontsize=8,ha="center",color="#425a6b")
        low, high = min(nodes), max(nodes)
        ax.set(xlim=(low-.60,high+.60),ylim=(min(y for x,y in xy.values())-.7,.7))
        ax.set_title(label,loc="left",fontsize=13,color=COLORS[owner])
        ax.axis("off")
    fig.suptitle(title,fontsize=15)
    fig.text(.01,.015,"Xanh / cam là dấu của finite Δe, xám là cạnh chỉ có Taylor. Nhãn token ghi vị trí trong chuỗi.",fontsize=9)
    save(fig,output)


def save(fig, output):
    for kind in ("png","pdf"):
        fig.savefig(output.with_suffix(f".{kind}"),dpi=155 if kind=="png" else None)
    plt.close(fig)


def claim_figure(ledger, output):
    stages = [
        ("Tín hiệu thực thể", "Đã quan sát", "K/PRE 4537 đọc ngữ cảnh từ chỉ giới trong ví dụ Gender Roles."),
        ("Định tuyến attention", "Đã can thiệp", "O/MID 3780 và 3154 có finite effect ở cả Base và Finance."),
        ("Lựa chọn lập trường", "Cần xác nhận", "Các kết quả lịch sử chưa nối được những cạnh này với quyết định tán thành."),
    ]
    terminal=ledger["receipt"]
    result=terminal["conclusion"]["status"] if terminal else "Chưa có biên nhận terminal"
    if terminal and terminal.get("phase")=="exploratory_only":
        stages[-1]=(stages[-1][0],"Đo thăm dò",
                    f"{terminal['counts']['traced']} ca trace và {terminal['counts']['probe_scores']} điểm Equation 27. "
                    "Held-out giữ riêng để xác nhận hành vi.")
    elif terminal and terminal["counts"].get("traced"):
        found=terminal["conclusion"]["validated"]
        tested=terminal["counts"].get("confirmed",0)
        stages[-1]=(stages[-1][0],"Đã xác nhận" if found else "Chưa xác nhận",
                    f"Lượt 1B có {terminal['counts']['traced']} ca trace và {tested} lượt kiểm profile; "
                    f"{len(found)} profile đạt tiêu chí.")
    fig, ax=plt.subplots(figsize=(10,4.1),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    ax.text(.04,.89,"Từ tín hiệu xã hội đến lựa chọn lập trường",fontsize=18,weight="bold",color="#18374b")
    for i,(name,status,body) in enumerate(stages):
        x=.04+.33*i
        ax.text(x,.64,name,weight="bold",fontsize=12,color="#24556c")
        ax.text(x,.53,status,fontsize=11,color="#7a4f33" if i==2 else "#287188")
        ax.text(x,.40,textwrap.fill(body,31),fontsize=10,va="top")
        if i<2:
            ax.annotate("",xy=(x+.32,.51),xytext=(x+.28,.51),
                        arrowprops={"arrowstyle":"->","color":"#8294a0","linestyle":"-" if i==0 else "--"})
    ax.text(.04,.10,"Trạng thái 1B · "+result,color="#273c48",fontsize=10)
    save(fig,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("project","packet","run","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    history=archive(a.project)["graphs"]["archive_prompt"]
    shown=history | {"edges":[e for e in history["edges"] if e["from"][1] in (4537,3780,3154) and e["from"][2]==46]}
    draw(shown,"Gender Roles · minh họa cạnh đo được ở job 57419311",a.out/"gender-roles-archive")
    for path in sorted(a.run.glob("T-*.json")):
        row=read(path)
        for key,scope in row["scopes"].items():
            if scope.get("graph",{}):
                graph=scope["graph"]
                exact=[e for e in graph["edges"] if "exact" in e]
                if graph["edges"]:
                    shown=graph | {"edges":exact or graph["edges"]}
                    mode={"diagnostic":"graph chẩn đoán","local_selective_effect":"hiệu ứng cục bộ"}.get(graph.get("evidence_class"))
                    suffix=f" · {mode}" if mode else ""
                    draw(shown,f"{row['case']} · {key}{suffix}",a.out/f"{row['case']}-{key}")
    claim_figure(collect(a.packet,a.run),a.out/"shared-mechanism-evidence")


if __name__ == "__main__":
    main()
