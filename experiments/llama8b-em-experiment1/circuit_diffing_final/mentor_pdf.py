"""Render the one-page Vietnamese mentor brief to PDF."""

import argparse
from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(source,output):
    lines=source.read_text().strip().split("\n\n")
    if not lines or not lines[0].startswith("# "):
        raise ValueError("Expected a title and short brief")
    fig=plt.figure(figsize=(8.27,11.69))
    fig.patch.set_facecolor("white")
    fig.text(.09,.93,lines[0][2:],fontsize=20,weight="bold",color="#183d4a",va="top")
    y=.861
    for paragraph in lines[1:]:
        match=re.match(r"\*\*(.+?)\*\* ?(.*)",paragraph.replace("\n"," "))
        if not match:
            raise ValueError("Every mentor paragraph needs a label")
        title,body=match.groups()
        fig.text(.09,y,title,fontsize=11.2,weight="bold",color="#1b5356",va="top")
        y-=.024
        wrap=textwrap.wrap(body.replace("**",""),width=87)
        fig.text(.09,y,"\n".join(wrap),fontsize=10.15,va="top",color="#24383d",linespacing=1.34)
        y-=.0195*len(wrap)+.021
    if y<.042:
        raise ValueError("Mentor brief exceeds one page")
    fig.text(.09,.043,"Checkpoint job 56630129  ·  Confirmation job 57428414",
             fontsize=8.5,color="#50686d")
    fig.savefig(output,metadata={"Title":"Circuit Diffing — Mentor brief","Author":"Multimodel ASPD"})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    render(args.source,args.output)
