"""Export a compact research-view payload and standalone scientific figures."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import matrix_stage

from .run import FUNCTIONS


def label(node, token):
    layer, matrix, feature = node
    return f"L{layer + 1} {matrix.removesuffix('_proj')} c{feature}\ntoken {token}"


def circuit_panel(ax, row):
    graph = row["graph"]
    edges = graph["edges"]
    endpoint = graph["endpoint"]["answer_query"]
    roots = {(*root, endpoint) for root in graph["roots"]}
    vertices = set(roots)
    for e in edges:
        for end in ("source", "target"):
            vertices.add((*e[end], e[f"{end}_token"]))
    stages = defaultdict(list)
    for vertex in sorted(vertices):
        stages[matrix_stage(vertex[:2])].append(vertex)
    order = sorted(stages)
    coords = {}
    for x, stage in enumerate(order):
        group = stages[stage]
        for y, vertex in enumerate(group, 1):
            coords[vertex] = (x, 1 - y / (len(group) + 1))
    finite = {(tuple(e["source"]), tuple(e["target"]), e["target_token"]): e
              for e in row["confirmation"][0]["edges"]}
    for e in edges:
        start = coords[(*e["source"], e["source_token"])]
        stop = coords[(*e["target"], e["target_token"])]
        estimate = finite[(tuple(e["source"]), tuple(e["target"]), e["target_token"])]["finite"]
        low, high = estimate["ci95"]
        ax.annotate("", xy=(stop[0] - .2, stop[1]), xytext=(start[0] + .2, start[1]),
                    arrowprops=dict(arrowstyle="->", lw=.8, color="#137c80" if low > 0 or high < 0 else "#919eaa",
                                    connectionstyle="arc3,rad=0.04", alpha=.75))
    for vertex, (x, y) in coords.items():
        ax.text(x, y, label(vertex[:3], vertex[3]), ha="center", va="center", fontsize=8,
                bbox=dict(facecolor="#d9f0e9" if vertex in roots else "#e8eff8",
                          edgecolor="#607d93", boxstyle="round,pad=0.3"))
    for root in roots:
        x, y = coords[root]
        ax.annotate("", xy=(len(order) - .1, .5), xytext=(x + .2, y),
                    arrowprops=dict(arrowstyle="->", color="#78634e", lw=.9, linestyle="dotted"))
    ax.text(len(order), .5, f"Answer digit 4\nlogit contrast\non token {endpoint}", va="center", fontsize=9)
    ax.set_xlim(-.45, len(order) + .95)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("M" + str(row["model"]) + " · " + row["function"].replace("_", " ") +
                 " · recursively traced candidate graph", loc="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--dashboard", required=True, type=Path)
    a = parser.parse_args()
    source = a.release / "summary.json"
    payload = json.loads(source.read_text())
    overview = []
    with PdfPages(a.release / "candidate_graphs.pdf") as pdf:
        for row in payload["rows"]:
            fig, ax = plt.subplots(figsize=(15, 8))
            circuit_panel(ax, row)
            fig.text(.08, .06, "Solid arrows: contextual component edges. Teal: finite signed CI excludes zero. "
                     "Dotted arrows: endpoint linkage evaluated by joint interventions. Search frontiers remain.")
            pdf.savefig(fig)
            plt.close(fig)
            contexts = []
            for c in row["confirmation"]:
                effects = {key: data for key, data in c["effects"].items() if "leave_one_out" not in key}
                contexts.append({key: value for key, value in c.items() if key != "individuals"} | {"effects": effects})
            overview.append({**row, "confirmation": contexts})
    fig, panels = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True, layout="constrained")
    for function, ax in zip(FUNCTIONS, panels, strict=True):
        rows = [row for row in payload["rows"] if row["function"] == function]
        for key, text, delta, color in (
            ("broad_read", "Broad group", -.18, "#525d83"),
            ("compact_read", "Compact group", 0., "#057e76"),
            ("best_single_read", "Discovery-selected singleton", .18, "#ae6333"),
        ):
            y = [row["model"] + delta for row in rows]
            effects = [row["confirmation"][0]["effects"][key]["specific"] for row in rows]
            ax.errorbar([e["mean"] for e in effects], y,
                        xerr=[[max(0., e["mean"] - e["ci95"][0]) for e in effects],
                              [max(0., e["ci95"][1] - e["mean"]) for e in effects]],
                        color=color, label=text, fmt="o", capsize=2)
        ax.set_title(function.replace("_", " ").capitalize())
        ax.set_yticks(range(1, 11), [f"M{i}" for i in range(1, 11)])
        ax.axvline(0, color="#9d9fa7", lw=.8)
        ax.set_xlabel("Native-read transfer, required minus blocked (logits)")
    panels[0].legend(loc="lower right", fontsize=8)
    fig.savefig(a.release / "held_out_read_transfer.svg")
    plt.close(fig)
    a.dashboard.write_text(json.dumps(dict(source_sha256=sha256(source), rows=overview),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
