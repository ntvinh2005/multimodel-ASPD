"""Render the measured package without converting missing phases into zeroes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.toy_m4_circuit_v1.common import write

from .train import SEEDS


def load(path):
    return json.loads(path.read_text())


def gather(run):
    terminal = run / "result.json"
    summary = load(terminal) if terminal.is_file() else {"status": "PARTIAL", "rows": {}}
    rows = summary["rows"]
    for name in ("checkpoint_selections.json",):
        path = run / name
        if path.is_file():
            for key, value in load(path).items():
                rows[key] = {**value, **rows.get(key, {})}
    for kind in ("donor", "discovery", "confirmation"):
        for path in sorted(run.glob(f"{kind}-*.json")):
            key = path.stem.split("-")[1]
            rows[key] = {**rows.get(key, {}), **load(path)}
    for i, seed in enumerate(SEEDS, 11):
        key = str(i)
        rows.setdefault(key, {"seed": seed, "status": "PENDING"})
        path = run / f"seed-{seed}" / "learning.json"
        rows[key]["curve"] = load(path) if path.is_file() else []
    return summary


def tables(out, summary):
    with (out / "comparisons.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "mode", "cohort", "arm", "exact", "digit", "overflow", "propagated_digit",
                         "change", "ci_low", "ci_high", "corrected", "corrupted", "relative_error_reduction"))
        for lineage in summary["rows"].values():
            for mode in ("confirmation", "alignment_confirmation"):
                if mode not in lineage:
                    continue
                for arm, region in lineage[mode]["comparisons"].items():
                    for cohort, value in region.items():
                        metrics = value["edited"]
                        ci = value["ci95"]["exact"] or (None, None)
                        writer.writerow((lineage["seed"], mode, cohort, arm, metrics["exact"], metrics["digits"],
                                         metrics["overflow"], metrics["propagation"], value["difference"]["exact"],
                                         *ci, value["corrected"], value["corrupted"], value["relative_error_reduction"]))


def plots(out, summary):
    for mode in ("curve", "screen"):
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), squeeze=False, sharey=True, constrained_layout=True)
        for ax, lineage in zip(axes.ravel(), summary["rows"].values(), strict=True):
            ax.set_title(f"Seed {lineage['seed']}")
            ax.set_ylim(0, 1.025)
            ax.grid(axis="y", alpha=.2)
            if mode == "curve":
                ax.set_xlabel("Native optimizer steps")
                curve = lineage.get("curve", [])
                if curve:
                    for name, color in (("no_carry", "#156776"), ("carry", "#b75231"), ("four_hop", "#7761a0")):
                        ax.plot([p["step"] for p in curve], [p[name] for p in curve], color=color, label=name)
                    for key in ("weak", "strong"):
                        if lineage.get(key):
                            step = lineage[key]["step"]
                            ax.axvline(step, ls="--", lw=1, color="#586776")
                            ax.annotate(f"{key} {step}", (step, .10 if key == "weak" else .2), fontsize=8)
                else:
                    ax.text(.5, .5, "Pending", transform=ax.transAxes, ha="center")
            else:
                ax.set_xlabel("Transplant strength λ")
                points = lineage.get("design", {}).get("screen", [])
                if points:
                    for scope, color in (("sender", "#156776"), ("connected", "#b75231")):
                        subset = [p for p in points if p["scope"] == scope and not p["aligned"]]
                        ax.plot([p["lambda"] for p in subset], [p["carry"] for p in subset], "o-", color=color, label=scope)
                    for p in (p for p in points if p["aligned"]):
                        ax.scatter(p["lambda"], p["carry"], color="#7761a0", marker="D", label="aligned")
                else:
                    ax.text(.5, .5, "Pending", transform=ax.transAxes, ha="center")
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc="lower right", fontsize=8)
        axes.ravel()[0].set_ylabel("Exact accuracy")
        name = "learning_curves" if mode == "curve" else "accuracy_by_strength"
        figure.savefig(out / (name + ".pdf"))
        figure.savefig(out / (name + ".png"), dpi=160)
        plt.close(figure)


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def report(out, summary):
    results = summary.get("status") == "MEASURED"
    text = ["# Shared carry-operator transplantation", "",
            f"Run status **{summary['status']}**.", "",
            f"Direct replications meeting all thresholds **{summary.get('replications', 'pending')} / 3**.", "",
            "| Seed | Weak step | Strong step | Scope | λ | Native carry | Transplanted carry | Corrected / corrupted |",
            "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in summary["rows"].values():
        c = r.get("confirmation", {}).get("comparisons", {}).get("shared", {}).get("carry", {})
        selection = r.get("design", {}).get("selection", {})
        text.append("| " + " | ".join(str(z) for z in (
            r["seed"], (r.get("weak") or {}).get("step", "—"), (r.get("strong") or {}).get("step", "—"),
            selection.get("scope", "—"), selection.get("lambda", "—"), pct(c.get("native", {}).get("exact")),
            pct(c.get("edited", {}).get("exact")), f"{c.get('corrected','—')} / {c.get('corrupted','—')}")) + " |")
    text += ["", "## Paired confirmation", ""]
    for r in summary["rows"].values():
        for key, name in (("confirmation","Direct"), ("alignment_confirmation","Aligned follow-up")):
            if key not in r:
                continue
            c = r[key]["comparisons"]
            e = c["shared"]["carry"]
            random = c["shared_vs_random"]["carry"]
            no_carry = c["shared"]["no_carry"]
            text += [f"**Seed {r['seed']} · {name}.** Carry exact change {pct(e['difference']['exact'])} "
                     f"with 95% interval {', '.join(pct(v) for v in (e['ci95']['exact'] or []))}. "
                     f"Change against random {pct(random['difference']['exact'])}. "
                     f"No-carry change {pct(no_carry['difference']['exact'])}. "
                     f"Relative carry error reduction {pct(e['relative_error_reduction'])}.", ""]
    if results:
        text += [
            "The direct replication criterion was met." if summary["criterion_met"] else
            "The direct replication criterion was unmet. Donor eligibility, the direction controls and the "
            "per-cohort outcomes show which constraints limited each lineage.", ""]
    else:
        text += ["The available receipts do not establish a transplantation verdict.", ""]
    text += ["The estimates pair arithmetic inputs within each trajectory. They do not treat the inputs as independent trained models.", "",
             "[Training curves](learning_curves.pdf) · [Accuracy by λ](accuracy_by_strength.pdf) · "
             "[Comparisons](comparisons.csv) · [Exact IDs and receipts](summary.json)", ""]
    (out / "REPORT.md").write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "out", "dashboard"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    payload = gather(args.run)
    tables(args.out, payload)
    plots(args.out, payload)
    report(args.out, payload)
    write(args.out / "summary.json", payload)
    write(args.dashboard, payload)


if __name__ == "__main__":
    main()
