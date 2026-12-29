"""Render vector paired graphs of the archived finite dependencies."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


def quoted(value):
    return json.dumps(value, ensure_ascii=False)


def build(view):
    edges = [e for e in view["edges"] if e.get("exact_total_dependency")]
    nodes = sorted({tuple(e[k]) for e in edges for k in ("from", "to")},
                   key=lambda n: (n[2], int(n[0].split(".")[2]), n[0], n[1]))
    ids = {n: i for i, n in enumerate(nodes)}
    stage = {"q_proj":0, "k_proj":0, "v_proj":0, "o_proj":1, "gate_proj":2, "up_proj":2, "down_proj":3}
    slot = lambda n: (int(n[0].split(".")[2]), stage[n[0].split(".")[-1]])
    levels = {layer: i for i, layer in enumerate(sorted({slot(n) for n in nodes}))}
    y = Counter()
    positions = {}
    for n in nodes:
        column = levels[slot(n)]
        positions[n] = (column * 215, y[column] * 80)
        y[column] += 1
    offset = (max(y.values()) + 1) * 95
    out = ["digraph gender {", "graph [overlap=true, splines=true, bgcolor=\"white\", labelloc=t,",
           'label="Gender roles · exact total dependencies · Δe = clean − ablated", fontsize=15, fontname="DejaVu Sans"];',
           'node [shape=box, style="rounded,filled", fillcolor="#f3f6f7", fontname="DejaVu Sans", fontsize=10];',
           'edge [fontname="DejaVu Sans", fontsize=8];']
    for owner, level in (("base", offset), ("finance", 0)):
        out.append(f'title_{owner} [shape=plaintext,label="{owner.title()}",pos="-128,{level+48}!"];')
        for n in nodes:
            x, ypos = positions[n]
            layer, site = n[0].split(".")[2], n[0].split(".")[-1].replace("_proj", "").upper()
            label = f'L{layer} {site} {n[1]}\n@{n[2]} {view["tokens"][n[2]].strip()}'
            participating = any(owner in e["exact_total_dependency"] and n in (tuple(e["from"]),tuple(e["to"])) for e in edges)
            border = "#006859" if n[1] in (4537,6589) else "#60757c"
            out.append(f'{owner}{ids[n]} [label={quoted(label)},pos="{x},{level-ypos}!",color="{border}",'
                       f'fontcolor="{"#152e36" if participating else "#87999e"}"];')
        for e in edges:
            d = e["exact_total_dependency"].get(owner)
            if d is None:
                continue
            value = d["exact_e_difference"]
            score = e["owners"].get(owner, {}).get("E")
            label = f'Δe {value:+.4f}' + (f'\nE {score:+.4f}' if score is not None else "")
            a, b = ids[tuple(e["from"])],ids[tuple(e["to"])]
            out.append(f'{owner}{a} -> {owner}{b} [label={quoted(label)},'
                       f'color="{"#245e97" if value >= 0 else "#af4328"}"];')
    return "\n".join(out+["}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.evidence.read_text())
    args.out.mkdir(exist_ok=False)
    for name, view in data["scopes"].items():
        dot = args.out / f"{name}.dot"
        dot.write_text(build(view))
        for extension in ("pdf", "png"):
            subprocess.run(["neato","-n2","-Gdpi=200",f"-T{extension}",str(dot),
                            "-o",str(dot.with_suffix("."+extension))],check=True)
