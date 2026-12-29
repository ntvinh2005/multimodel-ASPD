"""Package the M4 component graph, logical-state evidence and raw experiment receipts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from textwrap import fill

import matplotlib
import numpy as np

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_shared_v1.export import archive_json

from .common import PREVIOUS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def verify(folder, *, has_discovery=False):
    result = load_json(folder / "result.json")
    manifest = result["manifest"]
    assert manifest["seed"] == 2 and manifest["device"] == "cpu" and not manifest["smoke"]
    assert sha256(folder / "inputs.json") == manifest["inputs_sha256"]
    assert sha256(folder / "plan.json") == manifest["plan_sha256"]
    if has_discovery:
        assert sha256(folder / "discovery_inputs.json") == manifest["discovery_sha256"]
    for file, checksum in manifest["prior_inputs"].items():
        assert sha256(Path(file)) == checksum
    return result


def _edge_dict(edge, stats, supported, **scope):
    return dict(
        source=edge["source"],
        target=edge["target"],
        role=scope.get("role"),
        state=scope.get("state"),
        n=scope.get("n"),
        finite=stats,
        supported=supported,
    )


def edges_from_local(folder, name, stages):
    parsed = load_json(folder / name)
    raw = parsed[stages] if stages in parsed else {}
    for role, entries in raw.items():
        for edge in entries:
            for state, result in edge["states"].items():
                values = np.asarray(result["finite"])
                stats = summary(values, draws(np.ones(len(values))))
                lo, hi = stats["ci95"]
                yield _edge_dict(edge, stats, lo * hi > 0, role=role, state=state, n=len(values))


def global_edges(folder):
    records = load_json(folder / "edges.json")
    for entry in records.values():
        edge = entry["edge"]
        for ctx in entry["contexts"]:
            values = np.asarray(ctx["finite"])
            stats = summary(values, draws(np.ones(len(values))))
            lo, hi = stats["ci95"]
            yield _edge_dict(
                edge,
                stats,
                lo * hi > 0,
                role="global_KV_or_query",
                state=f"{ctx['bit']}:" + ",".join(map(str, ctx["states"])),
                n=len(values),
            )


def figures(path, data):
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis("off")
        ax.text(
            0.035,
            0.96,
            "M4 seed 2 · four-transit physical operator graph",
            fontsize=19,
            weight="bold",
        )
        diagram = [
            (
                0.04,
                0.72,
                "Operand retrieval at D4",
                data["operand"]["nodes"],
                data["operand"]["supported"],
            ),
            (0.04, 0.46, "Units carry at E1", data["source"]["nodes"], data["source"]["supported"]),
            (
                0.365,
                0.72,
                "L2 keys at E2–E5",
                [n for t in data["transit"] for n in t["keys"]],
                True,
            ),
            (
                0.365,
                0.46,
                "L1 writes and L2 values",
                [n for t in data["transit"] for n in t["content"]],
                True,
            ),
            (
                0.69,
                0.72,
                "Overflow attention receiver",
                data["receiver"],
                data["aggregation_supported"],
            ),
            (0.69, 0.46, "Overflow MLP relay", data["relay"], True),
        ]
        for x, y, title, nodes, status in diagram:
            ax.text(x, y + 0.09, title, fontsize=12, weight="bold")
            grouped = {}
            for layer, matrix, feature, _token in nodes:
                grouped.setdefault((layer, matrix), set()).add(feature)
            lines = [
                f"L{layer + 1} {m.replace('_proj', '')} {', '.join(map(str, sorted(ids)))}"
                for (layer, m), ids in sorted(grouped.items())
            ]
            ax.text(
                x,
                y + 0.06,
                "\n".join(fill(line, width=46) for line in lines),
                fontsize=8,
                va="top",
                bbox=dict(
                    boxstyle="round,pad=.5",
                    facecolor="#e7f3ec" if status else "#fcf2da",
                    edgecolor="#607b70",
                    linestyle="solid" if status else "dashed",
                ),
            )
        ax.annotate(
            "",
            (0.35, 0.745),
            (0.28, 0.745),
            arrowprops=dict(
                arrowstyle="->", linestyle="-" if data["operand"]["supported"] else "--"
            ),
        )
        ax.annotate("", (0.677, 0.745), (0.606, 0.745), arrowprops=dict(arrowstyle="->"))
        ax.annotate("", (0.677, 0.695), (0.606, 0.52), arrowprops=dict(arrowstyle="->"))
        ax.annotate("", (0.68, 0.48), (0.68, 0.655), arrowprops=dict(arrowstyle="->"))
        ax.text(
            0.045,
            0.13,
            (
                f"Whole-attention localization and component reconstruction are reported separately. "
                f"{data['passing_cells']}/{len(data['exact_contexts'])} component cells meet the exact floor."
            ),
            fontsize=10,
        )
        ax.text(
            0.045,
            0.085,
            "Per-token coordinates, finite state-specific edges and measured status are in operators.csv and edges.csv.",
            fontsize=10,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
        for bit, ax in enumerate(axes):
            rows = [r for r in data["exact_contexts"] if r["carry"] == bit]
            values = np.array([r["exact"]["component_joint"] / r["n"] for r in rows]).reshape(9, 9)
            img = ax.imshow(values, vmin=0, vmax=1, cmap="YlGn", aspect="equal")
            labels = [f"{a}/{b}" for a in (8, 9, 10) for b in (8, 9, 10)]
            ax.set_xticks(range(9), labels, rotation=50)
            ax.set_yticks(range(9), labels)
            ax.set(
                title=f"Incoming carry {bit}",
                xlabel="Digit 4 / digit 5 sums",
                ylabel="Digit 2 / digit 3 sums",
            )
            for j in range(9):
                for k in range(9):
                    frac = values[j, k]
                    if frac < 0.95:
                        ax.text(k, j, f"{frac:.0%}", ha="center", va="center", fontsize=8)
        fig.colorbar(img, ax=axes, label="Exact overflow")
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis("off")
        ax.set_title("Exact position-specific transit operators", fontsize=18, loc="left", pad=16)
        rows = []
        for transit in data["transit"]:
            content = {}
            for layer, matrix, feature, _token in transit["content"]:
                content.setdefault((layer, matrix), []).append(feature)
            label = "\n".join(
                f"L{layer + 1} {matrix} " + ", ".join(map(str, ids))
                for (layer, matrix), ids in sorted(content.items())
            )
            rows.append(
                [
                    f"Digit {transit['digit']} · token {11 - transit['digit']}",
                    ", ".join(str(node[2]) for node in transit["keys"]),
                    label,
                ]
            )
        table = ax.table(
            cellText=rows,
            colLabels=["E operand", "L2 propagation key IDs", "Carry-state write IDs"],
            colWidths=[0.19, 0.25, 0.56],
            cellLoc="left",
            bbox=(0.02, 0.37, 0.95, 0.53),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (row, _column), item in table.get_celld().items():
            item.set_edgecolor("#b6c9c5")
            if row == 0:
                item.set_facecolor("#e6f4ec")
        ax.text(0.025, 0.265, "Digit-4 D operand mediation", fontsize=12, weight="bold")
        ax.text(0.025, 0.22, "D4 L1 key c182 at token 1 feeds E4 at token 7.", fontsize=10)
        ax.text(
            0.025,
            0.18,
            "Finite edges into L1 down c212, c1016 and c965 also appear in the E4 restoration group.",
            fontsize=10,
        )
        ax.text(
            0.025,
            0.11,
            "Role decisions apply to the measured groups and states. Read edges.csv for individual finite effects.",
            fontsize=9,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def csvs(folder, data):
    with (folder / "cells.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        labels = list(data["exact_contexts"][0]["exact"])
        writer.writerow(["incoming_carry", "sum2", "sum3", "sum4", "sum5", "target", "n", *labels])
        for row in data["exact_contexts"]:
            writer.writerow(
                [
                    row["carry"],
                    *row["states"],
                    row["target"],
                    row["n"],
                    *(row["exact"][k] for k in labels),
                ]
            )
    with (folder / "operators.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["group", "digit", "layer_zero_based", "matrix", "id", "token_zero_based"])
        for state in data["transit"]:
            for role in ("keys", "content"):
                writer.writerows([role, state["digit"], *n] for n in state[role])
        for role in ("source", "operand"):
            writer.writerows([role, data[role]["digit"], *n] for n in data[role]["nodes"])
        writer.writerows(["operand_mediator", 4, *n] for n in data["operand"]["receiver"])
        for role in ("receiver", "relay"):
            writer.writerows([role, 6, *n] for n in data[role])
    with (folder / "edges.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "role",
                "context",
                "source_layer",
                "source_matrix",
                "source_id",
                "source_token",
                "target_layer",
                "target_matrix",
                "target_id",
                "target_token",
                "n",
                "finite_mean",
                "lower95",
                "upper95",
                "supported",
            ]
        )
        for e in data["edges"]:
            f = e["finite"]
            writer.writerow(
                [
                    e["role"],
                    e["state"],
                    *e["source"],
                    *e["target"],
                    e["n"],
                    f["mean"],
                    *f["ci95"],
                    e["supported"],
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("digit3", "local", "global", "out", "dashboard"):
        p.add_argument(
            "--" + name, dest="aggregate" if name == "global" else name, type=Path, required=True
        )
    p.add_argument("--residual", type=Path, required=True)
    p.add_argument("--precedence", type=Path, required=True)
    a = p.parse_args()
    gen, local, aggregate = (
        verify(a.digit3),
        verify(a.local),
        verify(a.aggregate, has_discovery=True),
    )
    assert len(aggregate["exact_contexts"]) == 162
    residual, followup = verify(a.residual), verify(a.precedence)
    residual_edges = (
        list(edges_from_local(a.residual, "operand.json", "finite_edges"))
        if "operand" in residual["confirmation"]
        else []
    )
    plan = load_json(a.aggregate / "plan.json")
    prior = load_json(PREVIOUS / "summary.json")
    confirmed_operand = residual["confirmation"].get("operand", local["operand"])
    mediated = all(v["confirmed"] for v in confirmed_operand.values())
    operand_receiver = (
        residual["discovery"]["operand"]["options"][1]
        if "operand" in residual["confirmation"]
        else local["path"]["transit"]
    )
    data = {k: v for k, v in aggregate.items() if k != "manifest"}
    data.update(
        source=dict(
            digit=2,
            nodes=local["selected_source"],
            supported=local["source_supported"],
            evidence=local["source"],
        ),
        source_used=plan["path"]["A"],
        operand=dict(
            digit=4,
            nodes=local["path"]["operand"],
            receiver=operand_receiver,
            supported=mediated,
            propagation=confirmed_operand,
            primary_propagation=local["operand"],
            generation=local["operand_generate"],
        ),
        digit3=dict(
            evidence=gen["generation"],
            selected=gen["decision"]["decision"],
            diagnostics=gen["diagnostic_counts"],
        ),
        transit=[
            dict(
                digit=int(digit),
                keys=p["keys"],
                content=p["generate"],
                propagate=all(
                    v["supported"]
                    for v in next(r for r in prior["local"] if r["digit"] == int(digit))[
                        "propagate"
                    ].values()
                ),
                generate=(int(digit) != 3 or gen["generation"]["supported"]),
            )
            for digit, p in sorted(plan["plans"].items())
        ],
        local_followup={k: v for k, v in residual.items() if k != "manifest"},
        precedence_followup={k: v for k, v in followup.items() if k != "manifest"},
        receiver=plan["path"]["R"],
        relay=plan["path"]["relay"],
        edges=[
            *edges_from_local(a.digit3, "confirmation.json", "finite_edges"),
            *edges_from_local(a.local, "source.json", "finite_edges"),
            *edges_from_local(a.local, "operand.json", "finite_edges"),
            *global_edges(a.aggregate),
            *residual_edges,
        ],
    )
    data["passing_cells"] = sum(
        r["exact"]["component_joint"] / r["n"] >= 0.95 for r in data["exact_contexts"]
    )
    data["complete"] = bool(
        data["aggregation_supported"]
        and data["source"]["supported"]
        and data["operand"]["supported"]
        and data["operand"]["generation"]["confirmed"]
        and gen["generation"]["supported"]
    )
    a.out.mkdir(parents=True, exist_ok=False)
    for folder, label in (
        (a.digit3, "digit3"),
        (a.local, "local"),
        (a.aggregate, "global"),
        (a.residual, "residual"),
        (a.precedence, "precedence"),
    ):
        archive_json(folder, a.out / label)
    (a.out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    a.dashboard.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    csvs(a.out, data)
    figures(a.out / "circuit.pdf", data)


if __name__ == "__main__":
    main()
