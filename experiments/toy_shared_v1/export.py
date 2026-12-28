"""Publish exact carry-path receipts, compact dashboard data and circuit diagrams."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def name(node):
    layer, matrix, feature = node
    return f"L{layer + 1} {matrix.removesuffix('_proj')} c{feature}"


def export_graph(pdf, row, title):
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"M{row['model']} · dictionary seed {row['seed']} · {title}",
                 loc="left", fontsize=15)
    data = row["path"]
    if "source" in data:
        stages = [
            ("Sender at edited operand", .04, data["source"], "#e9effb"),
            ("Receiver at answer query", .44, data["sink"], "#e0f3ef"),
        ]
        if "relay" in data:
            stages = [
                stages[0],
                ("Attention at answer query", .36, data["relay"]["attention"], "#e0f3ef"),
                ("MLP at answer query", .64, data["relay"]["mlp"], "#fff1d2"),
            ]
        for label, xs, nodes, color in stages:
            ax.text(xs, .92, label, fontsize=11, weight="bold")
            for i, node in enumerate(nodes):
                ax.text(xs + .14 * (i // 12), .867 - .037 * (i % 12), name(node),
                        fontsize=8, bbox=dict(facecolor=color, edgecolor="none", pad=2))
        arrows = dict(arrowstyle="->", lw=1.5, color="#365970")
        ends = [(.29, .35), (.52, .63), (.79, .88)] if "relay" in data else [(.32, .42), (.68, .83)]
        for index, (source, target) in enumerate(ends):
            style = {**arrows, "linestyle": "--"} if "relay" in data and index == 1 else arrows
            ax.annotate("", (target, .72), (source, .72), arrowprops=style)
        if "relay" in data:
            ax.annotate("", (.87, .69), (.53, .69),
                        arrowprops={**arrows, "connectionstyle": "arc3,rad=.52"})
        ax.text(ends[-1][1] + .01, .72, "Answer digit\nlogit contrast", fontsize=10, va="center")
    else:
        ax.text(.08, .74, "No eligible sender under the sealed search", fontsize=11)
    rows = []
    for r in row["contexts"]:
        if "effects" not in r:
            continue
        fx = r["effects"]
        rows.append([str(r["digit"]), str(r["chain"]), str(r["off_sum"]),
                     *(f"{fx[k]['mean']:.2f}" for k in ("pass", "off", "mediated", "replay")),
                     "Pass" if r["passes"] else "Partial"])
    if rows:
        table = ax.table(cellText=rows, colLabels=["Digit", "Chain", "Off sum", "Pass swap", "Off swap",
                                                 "Blocked", "Receiver replay", "Path test"],
                         cellLoc="right", loc="lower center", bbox=(0, .05, 1, .32))
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (ri, _), cell in table.get_celld().items():
            if ri == 0:
                cell.set_facecolor("#e0eaf2")
    detail = ("The dashed arrow marks the attention-to-MLP relay probe." if "relay" in data else
              "Mediation and finite edge evidence are separate.")
    fig.text(.08, .035, f"Values are signed target-logit contrasts. {detail}", fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_json(source, target):
    target.mkdir()
    for document in sorted(source.glob("*.json")):
        (target / (document.name + ".gz")).write_bytes(gzip.compress(document.read_bytes(), mtime=0))


def collect_context(r, folder):
    session = {k: r[k] for k in ("digit", "chain", "off_sum")}
    if "evidence" not in r:
        return session
    assert digest(folder / r["raw_file"]) == r["raw_sha256"]
    evidence = r["evidence"]
    on, off = evidence["arms"]["pass"], evidence["arms"]["off"]
    session.update(
        passes=evidence["validated"],
        effects={"pass": on["swap"], "off": off["swap"], "bypass": off["receiver_bypass"],
                 **{k: on[k] for k in ("native", "mediated", "replay", "lesion", "restore")}},
        unmet=[k for k, v in evidence["contrasts"].items() if v["ci95"][0] <= 0 and
               k not in ("necessity_control", "clean_restore_control")],
        direction_intervals=evidence["directions"],
        finite_edges=[
            {**{k: edge[k] for k in ("source", "sink")}, **{
                f"{arm}_{quantity}": float(np.mean(edge[arm][quantity]))
                for arm in ("pass", "off") for quantity in ("first_order", "finite")}}
            for edge in r["finite_edges"]],
    )
    if "relay_edges" in r:
        session["relay"] = {k: on[k] for k in ("attention_mediated", "added_mlp_block",
                            "relay_block_specificity", "relay_replay_specificity")}
        session["relay_edges"] = [
            {**{k: edge[k] for k in ("source", "sink")}, **{
                f"{arm}_{short}": float(np.mean(edge[arm][key]))
                for arm in ("pass", "off")
                for short, key in (("first_order", "first_order_context"), ("finite", "finite_effect"))}}
            for edge in r["relay_edges"]]
    return session


def collect_row(seed, model, plan, rows, folder):
    item = dict(seed=seed, model=model, path={k: v for k, v in plan.items() if k in ("source", "sink", "status")},
                contexts=[collect_context(row, folder) for row in rows if (row["seed"], row["model"]) == (seed, model)])
    assert len(item["contexts"]) == 4
    item["passes_all"] = all(c.get("passes", False) for c in item["contexts"])
    return item


def export_effects(path, studies):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["study", "seed", "model", "digit", "chain", "off_sum", "arm", "effect",
                         "mean", "ci95_low", "ci95_high"])
        for label, results in studies:
            for r in results["rows"]:
                if "evidence" not in r:
                    continue
                row_key = [label, *(r[k] for k in ("seed", "model", "digit", "chain", "off_sum"))]
                e = r["evidence"]
                for arm, outcomes in {**e["arms"], "paired_contrast": e["contrasts"]}.items():
                    for key, val in outcomes.items():
                        entries = [(f"{key}_{idx}", control) for idx, control in enumerate(val)] if isinstance(val, list) else [(key, val)]
                        for name, stat in entries:
                            writer.writerow([*row_key, arm, name, stat["mean"], *stat["ci95"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--discovery", type=Path, required=True)
    p.add_argument("--confirmation", type=Path, required=True)
    p.add_argument("--followup", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dashboard", type=Path, required=True)
    a = p.parse_args()
    result_path = a.confirmation / "result.json"
    result = json.loads(result_path.read_text())
    assert not result["manifest"]["smoke"]
    assert digest(a.discovery / "plan.json") == result["manifest"]["plan_sha256"]
    assert digest(a.confirmation / "inputs.json") == result["manifest"]["inputs_sha256"]
    assert len(result["rows"]) == 36
    a.out.mkdir(parents=True, exist_ok=False)
    archive_json(a.discovery, a.out / "discovery")
    archive_json(a.confirmation, a.out / "confirmation")
    rows = [
        collect_row(seed, model, result["plans"][f"{seed}:M{model}"], result["rows"], a.confirmation)
        for seed in (0, 1, 2) for model in (3, 6, 10)
    ]
    validated = [r["model"] for r in rows if r["seed"] == 0 and r["passes_all"]]
    summary = dict(seed0_validated_models=validated, shared=len(validated) >= 2, rows=rows,
                   result_sha256=digest(result_path))
    followup = []
    studies = [("initial", result)]
    if a.followup:
        extended = json.loads((a.followup / "result.json").read_text())
        plan = json.loads((a.followup / "plan.json").read_text())
        assert digest(a.followup / "plan.json") == extended["manifest"]["plan_sha256"]
        assert digest(a.followup / "inputs.json") == extended["manifest"]["inputs_sha256"]
        assert plan["first_result_sha256"] == digest(result_path) and len(extended["rows"]) == 8
        followup = [collect_row(0, model, plan[f"M{model}"], extended["rows"], a.followup) for model in (6, 10)]
        followup[1]["path"]["relay"] = {k: plan[k] for k in ("attention", "mlp")}
        archive_json(a.followup, a.out / "followup")
        studies.append(("followup", extended))
        summary["followup"] = dict(rows=followup, shared=all(r["passes_all"] for r in followup),
                                   result_sha256=digest(a.followup / "result.json"))
    export_effects(a.out / "effects.csv", studies)
    with PdfPages(a.out / "circuit_diagrams.pdf") as pdf:
        for row in rows:
            export_graph(pdf, row, "conditional carry transfer")
        for row in followup:
            export_graph(pdf, row, "fresh receiver-extension test")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    a.dashboard.write_text(json.dumps(summary, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
