"""Render slide-ready GG3 circuit cards from the sealed adjudication."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

GREEN = "#0e6b59"
AMBER = "#a35d14"
INK = "#242837"
MUTED = "#565e6c"


def card(ax, x, y, label, color=INK):
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.51, y - 0.16),
            1.02,
            0.32,
            boxstyle="round,pad=0.03",
            facecolor="#f2f6f7",
            edgecolor=color,
            linewidth=1.3,
        )
    )
    ax.text(x, y, label, ha="center", va="center", color=color, fontsize=9.5, linespacing=1.13)


def edge(ax, x1, y1, x2, y2, text, verified=True, dy=0.1):
    color = GREEN if verified else AMBER
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        color=color,
        linewidth=1.45,
        linestyle="-" if verified else "--",
    )
    ax.add_patch(arrow)
    ax.text(
        (x1 + x2) / 2,
        (y1 + y2) / 2 + dy,
        text,
        ha="center",
        va="center",
        color=color,
        fontsize=8.6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
    )


def canvas(ax, title):
    ax.set(xlim=(0, 7.25), ylim=(0, 2.9))
    ax.axis("off")
    ax.text(0.05, 2.78, title, fontsize=15, color=INK, fontweight="bold")
    ax.text(0.74, 2.36, "MONTH TOKEN", ha="center", fontsize=9, color=MUTED)
    ax.text(5.55, 2.36, "CONTINUATION TOKEN", ha="center", fontsize=9, color=MUTED)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    d = json.loads(args.summary.read_text())
    fig, (a, b) = plt.subplots(2, 1, figsize=(15.0, 7.8), layout="constrained")
    canvas(a, "Gemma · the V branch reaches multiple physical O receivers")
    card(a, 0.85, 1.62, "L15 Down\nMID:7417")
    card(a, 2.26, 1.62, "L16 V\nPRE:1529", GREEN)
    for y, k in ((1.93, 5801), (1.29, 5811), (0.65, 1261)):
        card(a, 4.41, y, f"L16 O\nMID:{k}", GREEN)
        edge(a, 2.81, 1.62, 3.86, y, "E2", dy=0.04)
    upstream = d.get("gemma:staged", {}).get("5801", {}).get("qualified", False)
    edge(a, 1.4, 1.62, 1.7, 1.62, "E3", upstream, dy=0.18)
    for y, k in ((1.29, 5811), (0.65, 1261)):
        card(a, 6.25, y, f"L16 Down\nMID:{k}", GREEN)
        edge(a, 4.96, y, 5.69, y, "E2/E4", dy=0.13)
    card(a, 2.26, 0.42, "L16 Q group\n4312 + 4461")
    edge(a, 2.77, 0.47, 3.89, 1.16, "convergence not qualified", False, dy=-0.11)
    a.text(5.63, 1.96, "O/5801 enters the OT candidate match", color=MUTED, fontsize=9)
    canvas(b, "Granite · staged transfer and continuation-side MLP")
    card(b, 0.85, 1.67, "L20 Down\nMID:7417")
    card(b, 2.26, 1.67, "L22 V\nPRE:1529", GREEN)
    card(b, 4.41, 1.67, "L22 O\nMID:3821", GREEN)
    qual = d.get("granite:staged", {}).get("3821", {}).get("qualified", False)
    edge(b, 1.4, 1.67, 1.7, 1.67, "E3", qual, dy=0.18)
    edge(b, 2.81, 1.67, 3.86, 1.67, "E2", dy=0.16)
    receivers = sorted(d.get("granite:downstream", {}).values(), key=lambda v: v["matrix"])
    for y, row in zip((2.03, 1.43, 0.83), receivers, strict=False):
        label = row["matrix"].removeprefix("mlp_").title()
        ok = row["qualified"]
        card(b, 6.25, y, f"L22 {label}\nMID:{row['id']}", GREEN if ok else AMBER)
        edge(b, 4.96, 1.67, 5.7, y, "E2/E4" if ok else "tested", ok, dy=0.12)
    card(b, 2.26, 0.46, "L19 Q group\n4312 + 1149 +\n8083 + 1386")
    b.text(
        3.06,
        0.43,
        "L19 routing and L22 content are separate measured branches.",
        fontsize=9,
        color=MUTED,
    )
    fig.suptitle(
        "Temporal retrieval at the ASPD component level", fontsize=21, color=INK, fontweight="bold"
    )
    fig.text(
        0.5,
        0.003,
        "Solid · independently qualified in its stated boundary     Dashed · discovery, failed controls or unresolved",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(args.output, dpi=180, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
