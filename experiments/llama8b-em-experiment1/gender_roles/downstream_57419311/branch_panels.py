"""Lay paired, signed, exact-tested downstream branches out on one layer grid."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess

from downstream import BRANCHES, layer
from export_gender_diff import D, OWNERS, P, pair, read
from figures import quoted


def draw(scope, downstream):
    walks=scope["downstream_walks"]
    data={pair(row):row for row in scope["edges"]}
    links={m:{(P,x) for x in BRANCHES if (P,x) in data}|{(P,D)} for m in OWNERS}
    anchors={n for path in walks.values() for n in map(tuple,path)}|{P}
    tracks=defaultdict(list)
    for n in sorted(anchors,key=lambda n:(layer(n),n[2],n[0],n[1])):
        tracks[layer(n)].append(n)
    slots={n:((layer(n)-13)*235,-i*92) for group in tracks.values() for i,n in enumerate(group)}
    ids={n:i for i,n in enumerate(slots)}
    for name,path in walks.items():
        owner=name.rsplit("-",1)[1]
        links[owner].update(zip(map(tuple,path),map(tuple,path[1:])))
    s=["digraph paired {",
       'graph [bgcolor="white", overlap=true, splines=true, labelloc=t, '
       'label="Signed Edge Score E and exact Δe · projection roles", fontsize=15, fontname="DejaVu Sans"];',
       'node [shape=box, style="rounded,filled", fillcolor="#f4f7f7", fontname="DejaVu Sans", fontsize=9];',
       'edge [fontname="DejaVu Sans", fontsize=8];']
    names={"q":"Query","k":"Key","v":"Value","o":"Attention output","gate":"MLP gate","up":"MLP up","down":"MLP output"}
    width=max(x for x,_ in slots.values())+240
    for idx,owner in enumerate(OWNERS):
        start=idx*width
        title="Llama Base" if owner=="base" else "Risky Finance"
        s.append(f'{owner}_title [shape=plaintext,label={quoted(title)},pos="{start+400},115!"];')
        listed={n for e in links[owner] for n in e}
        for n,(x,y) in slots.items():
            site=n[0].split(".")[-1].replace("_proj","")
            bank="PRE" if site in ("q","k","v") else "MID"
            token=scope["tokens"][n[2]].strip()
            label=f'L{layer(n)} {names[site]}\n{bank} {n[1]} · {token} @{n[2]}'
            c="#0e6571" if n in listed else "#c2cccd"
            t="#142c2e" if n in listed else "#8d9999"
            s.append(f'{owner}{ids[n]} [label={quoted(label)},pos="{start+x},{y}!",color="{c}",fontcolor="{t}"];')
        for a,b in sorted(links[owner]):
            row=data.get((a,b),{})
            e=row.get("owners",{}).get(owner,{})
            d=row.get("exact_total_dependency",{}).get(owner,{})
            if "exact_e_difference" not in d:
                continue
            score=e.get("E")
            delta=d["exact_e_difference"]
            rank=e.get("rank")
            tag=f"Δe {delta:+.3f}"
            if score is not None:
                tag+=f"\nE {score:+.3f}"+(f" · #{rank}" if rank else "")
            if a==P and b in BRANCHES and "transport" in downstream:
                t=next(x for x in downstream["transport"][owner] if tuple(x["receiver"])==b)
                h=max(t["heads"],key=lambda u:abs(u["receiver_read_on_observed_delta"]))
                tag+=f'\nhead {h["query_head"]}'
            color="#216485" if delta>=0 else "#b34d2b"
            style="solid" if (a,b) in links[OWNERS[1-idx]] else "dashed"
            s.append(f'{owner}{ids[a]} -> {owner}{ids[b]} [label={quoted(tag)},color="{color}",style={style}];')
    return "\n".join(s+["}"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=read(args.evidence)
    args.output.mkdir()
    for name, scope in data["scopes"].items():
        if "downstream_walks" not in scope:
            continue
        dot=args.output/f"{name}.dot"
        dot.write_text(draw(scope,data["downstream"]))
        for ext in ("pdf","png"):
            subprocess.run(["neato","-n2","-Gdpi=175",f"-T{ext}",str(dot),
                            "-o",str(dot.with_suffix("." + ext))],check=True)
