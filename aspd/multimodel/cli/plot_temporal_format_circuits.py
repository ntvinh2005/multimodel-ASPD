"""Render paired same-anchor Taylor witnesses and archived isolated response matrices."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.cli.plot_temporal_format import matrix_plot
from aspd.multimodel.posthoc.ids import ComponentId


def placements(edges, cluster):
    role = "supernode" if cluster else "component"
    by_node = defaultdict(list)
    rank = {}
    for node in ("source", "target"):
        for edge in edges:
            component = ComponentId.from_key(edge[node])
            label = edge[node + "_supernode"] if cluster else edge[node].split(".", 1)[1]
            if component.key not in by_node[label]:
                by_node[label].append(component.key)
            rank[label] = min(rank.get(label, component.matrix.order), component.matrix.order)
    by_order = defaultdict(list)
    for label, order in rank.items():
        by_order[order].append(label)
    positions = {}
    for x, order in enumerate(sorted(by_order)):
        labels = sorted(by_order[order])
        for i, label in enumerate(labels):
            positions[label] = (x, (i - (len(labels) - 1) / 2) * .6)
    return positions, role


def render(ax, edges, cluster):
    positions, role = placements(edges, cluster)
    offsets = defaultdict(int)
    for row in edges:
        src, dst = (
            (row[k + "_supernode"] if cluster else row[k].split(".", 1)[1]) for k in ("source", "target")
        )
        if src == dst:
            continue
        offset = offsets[src, dst]
        offsets[src, dst] += 1
        (x, y), (a, b) = positions[src], positions[dst]
        color = "#b12a32" if row["E"] < 0 else "#164771"
        ax.add_patch(FancyArrowPatch((x, y), (a, b), arrowstyle="-|>", shrinkA=20, shrinkB=20,
                       color=color, connectionstyle=f"arc3,rad={.15 + .1*offset}", mutation_scale=13,
                       linewidth=min(2.7, .7+4*row["w"])))
        ax.text((x+a)/2, (y+b)/2-.22-.12*offset, f'{row["w"]:.3g}', color=color, ha="center", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    for label, pos in positions.items():
        ax.text(*pos, label, ha="center", va="center", fontsize=8,
                bbox={"boxstyle": "round,pad=.3", "facecolor": "#eef4fa", "edgecolor": "#52718e"})
    if positions:
        xs, ys = zip(*positions.values(), strict=True)
        ax.set(xlim=(min(xs)-.75, max(xs)+.75), ylim=(min(ys)-.65, max(ys)+.65))
    ax.set_title(f"{role.capitalize()} view · {edges[0]['format']} · anchor {edges[0]['anchor'][:12]}")
    ax.axis("off")


def taylor_figures(root, out):
    sealed(root)
    pairs = defaultdict(lambda: defaultdict(list))
    for r in jsonl(root / "internal_taylor.jsonl"):
        pairs[r["model"], r["field"], r["point"], r["group"]][r["format"], r["anchor"]].append(r)
    emitted = set()
    for (model, field, point, group), choices in sorted(pairs.items()):
        key = (model, field, point)
        if key in emitted:
            continue
        by_format = defaultdict(list)
        for (fmt, _), rows in choices.items():
            by_format[fmt].append(rows)
        if set(by_format) != {"day_first", "iso"}:
            continue
        def pairs_key(rows):
            head = rows[0]
            cell, suffix, query = head["id"].rsplit("/", 3)[1:]
            return (0 if cell in ("A", "B") else 1, suffix, query)
        common = set(map(pairs_key, by_format["day_first"])) & set(map(pairs_key, by_format["iso"]))
        if not common:
            continue
        pair = min(common)
        fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout="constrained")
        for i, fmt in enumerate(("day_first", "iso")):
            rows = next(r for r in by_format[fmt] if pairs_key(r) == pair)
            edges = sorted(rows, key=lambda r: (-r["w"], r["source"], r["target"]))[:6]
            render(axes[i, 0], edges, False)
            render(axes[i, 1], edges, True)
        fig.suptitle(f"{model} · {field} · {point} · {group} · retained Taylor edges\n"
                     "Arrow labels show normalized weights. Blue is positive E. Red is negative E.")
        fig.savefig(out / f"{model}-{field}-{point}-taylor.png", dpi=200, facecolor="white")
        plt.close(fig)
        emitted.add(key)


def exact_figures(root, out):
    sealed(root)
    by = defaultdict(list)
    for r in jsonl(root / "responses.jsonl"):
        if r.get("status") == "measured" and r["arm"] == "candidate":
            by[r["circuit"], r["format"], r["anchor"]].append(r)
    emitted = set()
    for (circuit, fmt, anchor), rows in sorted(by.items()):
        key = circuit, fmt
        if key in emitted or not any(r["patch_gate_active"] and r["target_gate_active"] for r in rows):
            continue
        vertices = sorted({r["target"] for r in rows})
        edges = sorted({(r["source"], r["receiver"]) for r in rows})
        values = np.full((len(edges), len(vertices)), np.nan)
        for row in rows:
            values[edges.index((row["source"], row["receiver"])), vertices.index(row["target"])] = row["response"]
        def short(component):
            return component.split(".", 1)[1]

        matrix_plot([(f"{fmt} · anchor {anchor[:12]}", [short(x) for x in vertices],
                      [f"{short(u)} → {short(v)}" for u, v in edges], values)],
                    f"{circuit} · isolated internal response", "Patched minus clean / independent clean scale",
                    out / f"{circuit}-{fmt}-exact.png")
        emitted.add(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", required=True, type=Path)
    parser.add_argument("--exact", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    taylor_figures(args.cluster, args.output)
    if args.exact:
        exact_figures(args.exact, args.output)


if __name__ == "__main__":
    main()
