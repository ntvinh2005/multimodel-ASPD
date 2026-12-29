"""Rebuild the matched Base and Finance fork graph from public receipts."""

import argparse
import json
from pathlib import Path
import subprocess

from circuit_readback import OWNERS, read


def node_title(node, token):
    path,c,t=node
    layer=path.split(".")[2]
    projection=path.split(".")[-1].replace("_proj","")
    bank="PRE" if projection in ("q","k","v") else "MID"
    return f"L{layer} {projection.upper()} / {bank} {c}\n{token} @{t}"


def draw(data):
    scope=data["scopes"]["prompt"]
    tokens={tuple(x["node"]):x["token"] for x in scope["components"]}
    rows=['digraph paired {',
          'graph [bgcolor="white",splines=true,overlap=true,labelloc=t,label="Gender roles · matched downstream forks · prompt only",fontname="DejaVu Sans",fontsize=17];',
          'node [shape=box,style="rounded,filled",fillcolor="#f3f7f7",fontname="DejaVu Sans",fontsize=11];',
          'edge [fontname="DejaVu Sans",fontsize=10];']
    for panel,owner in enumerate(OWNERS):
        center=panel*480
        name="Llama Base" if owner=="base" else "Risky Finance"
        rows.append(f'owner{panel} [shape=plaintext,label={json.dumps(name)},pos="{center},20!",fontsize=15];')
        for j,group in enumerate(scope["forks"].values()):
            src=tuple(group["source"])
            anchor=center-110
            y=-68-j*175
            source=f"source{panel}{j}"
            rows.append(f'{source} [label={json.dumps(node_title(src,tokens[src]))},pos="{anchor},{y}!"];')
            arms=group["receivers"]
            first=max(range(len(arms)),key=lambda i:abs(arms[i]["owners"][owner]["exact_e_difference"]))
            for i,r in enumerate(arms):
                target=tuple(r["receiver"])
                value=r["owners"][owner]
                receiver=f"receiver{panel}{j}{i}"
                dest_y=y+29-i*68
                rows.append(f'{receiver} [label={json.dumps(node_title(target,tokens[target]))},'
                            f'pos="{center+150},{dest_y}!"];')
                score=f'E {value["E"]:+.4f}\nΔe {value["exact_e_difference"]:+.4f}'
                color="#006859" if first==i else "#879799"
                width=2.8 if first==i else 1.4
                rows.append(f'{source} -> {receiver} [label={json.dumps(score,ensure_ascii=False)},'
                            f'color="{color}",penwidth={width}];')
    return "\n".join(rows+["}"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    dot=args.output.with_suffix(".dot")
    dot.write_text(draw(read(args.evidence)))
    for fmt in ("pdf","png"):
        subprocess.run(["neato","-n2","-Gdpi=200",f"-T{fmt}",str(dot),"-o",
                        str(dot.with_suffix("."+fmt))],check=True)
