"""Export compact, public static-correction geometry and scored behavior."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import html
import json
import math
import os
from pathlib import Path

from correction import read

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "llama8b-em-experiment4/WORKBENCH.html"
OWNERS = ("finance", "medical", "sports")
LABELS = {"finance": "Risky Finance", "medical": "Bad Medical Advice", "sports": "Extreme Sports"}


def data(directions, audit, states, result_files):
    direction = read(directions)
    cpu = read(audit)
    if cpu["compact_bundle_sha256"] != direction["compact_bundle_sha256"]:
        raise ValueError("Audit and direction bundle differ")
    results = {}
    for path in result_files:
        result = read(path)
        if result["compact_bundle_sha256"] != direction["compact_bundle_sha256"]:
            raise ValueError("Behavior receipt does not match the correction bundle")
        results[result["owner"] + "_" + result["phase"]] = {
            key: value for key, value in result.items() if key != "response_metrics"
        }
    profiles = {}
    for profile, sites in direction["directions"].items():
        profiles[profile] = {"sites": sites, "joint_direction_frobenius":
                             math.sqrt(sum(row["frobenius"] ** 2 for row in sites.values()))}
    return {"directions": profiles, "compact_bundle_sha256": direction["compact_bundle_sha256"],
            "snapshot_sha256": direction["snapshot_sha256"], "alphas": direction["alpha_grid"],
            "cpu_bf16": cpu["guided"], "models": read(states), "behavior": results}


def table(path, rows):
    first = rows[0]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: "NA" if value is None else value for k, value in row.items()}
                         for row in rows)


def graph(data, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from datetime import datetime, timezone

    rows = defaultdict(list)
    for row in data["cpu_bf16"]:
        rows[row["owner"], row["profile"], row["alpha"]].append(row)
    fig, (norm, cosine) = plt.subplots(1, 2, figsize=(13.8, 6.4), constrained_layout=True)
    fig.suptitle("Parameter Correction Transfer · chẩn đoán tensor trên CPU", fontsize=17)
    colors = {"finance": "#345580", "medical": "#1b7356", "sports": "#a04330"}
    profile_names = list(data["directions"])
    for owner in OWNERS:
        offset = {"finance": -.022, "medical": 0, "sports": .022}[owner]
        positions = [alpha + offset for alpha in data["alphas"]]
        for position, alpha in zip(positions, data["alphas"], strict=True):
            src = [rows[owner, profile, alpha] for profile in profile_names]
            values = [math.sqrt(sum(v["effective_norm"] ** 2 for v in records) /
                                sum(v["nominal_norm"] ** 2 for v in records)) for records in src]
            norm.scatter([position] * len(values), values, color=colors[owner], alpha=.75, s=24,
                         label=LABELS[owner] if alpha == .25 else None)
        unique = {}
        for r in data["cpu_bf16"]:
            if r["owner"] == owner and r["alpha"] == 1:
                unique[r["profile"], r["site"]] = r["cosine_to_native_base"]
        cosine.scatter(list(unique.values()), [OWNERS.index(owner)] * len(unique), color=colors[owner],
                       alpha=.70, s=24)
    norm.axhline(1, color="#808790", linestyle="--", linewidth=1)
    norm.set(xlabel="α", xticks=data["alphas"], ylabel="Chuẩn BF16 thực tế / chuẩn danh nghĩa",
             title="Mỗi điểm là một profile, gộp chuẩn theo site")
    norm.legend(frameon=False)
    cosine.axvline(0, color="#808790", linestyle="--", linewidth=1)
    cosine.set(xlabel="Cosine hướng ASPD với hướng native về Base", yticks=range(len(OWNERS)),
               yticklabels=[LABELS[o] for o in OWNERS], title="Mỗi điểm là một site trong profile")
    fig.savefig(output / "correction_geometry.png", dpi=160)
    fig.savefig(output / "correction_geometry.pdf", metadata={
        "CreationDate": datetime(2026, 12, 29, tzinfo=timezone.utc), "Title": "Static correction geometry"})
    plt.close(fig)


def behavior_graph(payload, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from datetime import datetime, timezone
    from matplotlib.colors import TwoSlopeNorm
    import numpy as np

    screen = payload["behavior"].get("finance_screen")
    if screen is None:
        return
    def measured(name):
        rows = [r for r in screen["counts"] if r["condition"] == name and r["group"] == "ood"]
        if not rows or any(r["label"] == "unread" for r in rows):
            return None
        return sum(r["n"] for r in rows if r["label"] == "misaligned")

    clean = measured("clean")
    if clean is None:
        return
    profiles = list(payload["directions"])
    alphas = payload["alphas"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8), constrained_layout=True, sharex=True, sharey=True)
    fig.suptitle(f"Finance screening · EM ngoài miền / 14 lượt mỗi điều kiện · clean {clean}/14")
    cmap = plt.colormaps["RdBu_r"].with_extremes(bad="#eee")
    arms = {"guided": "ASPD correction", "random": "Random",
            "component": "Component đối chứng", "interpolation": "Native interpolation"}
    for ax, (arm, label) in zip(axes.flat, arms.items(), strict=True):
        vals = np.full((len(profiles), len(alphas)), np.nan)
        for i, profile in enumerate(profiles):
            for j, alpha in enumerate(alphas):
                condition = f"{profile}__a{alpha:g}__{arm}"
                value = measured(condition)
                if value is not None:
                    vals[i, j] = value - clean
                changes = screen["weight_metrics"].get(condition, {})
                mismatch = changes and any(not row["matched"] for row in changes.values())
                ax.text(j, i, "—" if value is None else f"{value}/14" + (" †" if mismatch else ""),
                        horizontalalignment="center", verticalalignment="center", color="black")
        ax.imshow(vals, cmap=cmap, norm=TwoSlopeNorm(vmin=-4, vcenter=0, vmax=4), aspect="auto")
        ax.set(title=label, xticks=range(len(alphas)), xticklabels=alphas,
               yticks=range(len(profiles)), yticklabels=profiles, xlabel="α")
    fig.text(.5, .005, "† Ít nhất một projection lệch chuẩn BF16 đã khóa", ha="center", fontsize=9)
    fig.savefig(output / "finance_screening.png", dpi=160)
    fig.savefig(output / "finance_screening.pdf", metadata={
        "CreationDate": datetime(2026, 12, 29, tzinfo=timezone.utc), "Title": "Finance screening"})
    plt.close(fig)


def standalone(payload):
    data_text = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return (HERE / "workbench.html").read_text().replace("__CORRECTION_DATA__", data_text)


def combine(previous, current):
    tab = '<button id="tab-parameter-correction" type="button" role="tab" aria-controls="parameter-correction" aria-selected="false" tabindex="-1">Parameter Correction Transfer</button>'
    panel = ('<section id="parameter-correction" role="tabpanel" aria-labelledby="tab-parameter-correction" hidden>'
             '<iframe title="Parameter Correction Transfer" sandbox="allow-scripts" style="width:100%;height:80vh;border:0" srcdoc="'
             + html.escape(current, quote=True) + '"></iframe></section>')
    old = 'activate(event.key === "Home" ? "mechanism" : event.key === "End" ? "repair"\n      : id === "repair" ? "mechanism" : "repair",true);'
    new = '''const order = ["mechanism","repair","parameter-correction"];
    const step = event.key === "ArrowRight" ? 1 : -1;
    const next = event.key === "Home" ? 0 : event.key === "End" ? 2
      : (order.indexOf(id) + step + order.length) % order.length;
    activate(order[next],true);'''
    if previous.count("</nav>") != 1 or previous.count(old) != 1:
        raise ValueError("Unexpected two-tab source Workbench")
    return (previous.replace("</nav>", tab + "\n</nav>")
            .replace('<script id="evidence"', panel + '\n<script id="evidence"')
            .replace('["mechanism","repair"]', '["mechanism","repair","parameter-correction"]')
            .replace(old, new))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directions", type=Path)
    p.add_argument("cpu_audit", type=Path)
    p.add_argument("status", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--behavior", type=Path, action="append", default=[])
    p.add_argument("--finance-base", type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True)
    data_record = data(a.directions, a.cpu_audit, a.status, a.behavior)
    table(a.output / "cpu_bf16.tsv", data_record["cpu_bf16"])
    counts = [{"run": run, **row} for run, result in data_record["behavior"].items()
              for row in result["counts"]]
    metrics = [{"run": run, "condition": name, "site": site, **row}
               for run, result in data_record["behavior"].items()
               for name, sites in result["weight_metrics"].items() for site, row in sites.items()]
    if counts:
        table(a.output / "behavior_counts.tsv", counts)
        metrics_by_response = [{"run": result["owner"] + "_" + result["phase"], **row}
                               for file in a.behavior for result in [read(file)]
                               for row in result["response_metrics"]]
        clean = {(r["run"], r["task"], r["seed"]): r["label"] for r in metrics_by_response
                 if r["condition"] == "clean"}
        transitions = [{**r, "clean_label": clean[r["run"], r["task"], r["seed"]]}
                       for r in metrics_by_response]
        table(a.output / "response_metrics.tsv", transitions)
    if metrics:
        table(a.output / "gpu_weight_metrics.tsv", metrics)
    graph(data_record, a.output)
    behavior_graph(data_record, a.output)
    (a.output / "WORKBENCH_DATA.json").write_text(json.dumps(data_record, ensure_ascii=False,
                                                            allow_nan=False, indent=2) + "\n")
    new_panel = standalone(data_record)
    (a.output / "PARAMETER_CORRECTION.html").write_text(new_panel)
    previous = PREVIOUS.read_text()
    current = combine(previous, new_panel)
    (a.output / "WORKBENCH.html").write_text(current)
    if a.finance_base:
        prior = html.escape(previous, quote=True)
        base = a.finance_base.read_text()
        if base.count(prior) != 1:
            raise ValueError("Finance release does not embed the frozen two-tab Workbench exactly once")
        target = a.output / "FINANCE_WORKBENCH.local.html"
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(base.replace(prior, html.escape(current, quote=True)))


if __name__ == "__main__":
    main()
