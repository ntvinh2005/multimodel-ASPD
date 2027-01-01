"""Export the verified final run, historical comparisons and vector figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np

from .run import ARMS, HERE, load_json, sha256, write
from .verify import verify

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

EXPERIMENTS = HERE.parent
OUTPUT = HERE / "results"
DASHBOARD = Path("multimodel_dashboard/src/workbench/data/toyFinal.json")
COHORTS = (
    ("carry", "All carry"), ("no_carry", "No carry"), ("one_step", "One step"),
    ("one_hop", "One hop"), ("two_hop", "Two hops"), ("three_hop", "Three hops"),
    ("four_hop", "Four hops"), ("mixed", "Mixed carry"),
)
LABELS = dict(zip(ARMS, ("Native", "Accepted", "Latest", "Hybrid", "Matched random"), strict=True))
COLORS = dict(zip(ARMS, ("#576175", "#285d99", "#b95521", "#007f70", "#835aa5"), strict=True))
CRITERIA = {
    "overflow_bit_exact": "Overflow logits identical",
    "gain_at_least_two_points": "Carry gain at least 2 pp",
    "paired_gain_positive": "Positive paired carry improvement",
    "no_additional_false_carry": "No additional false carry",
    "true_carry_within_five_points": "True carry within 5 pp",
    "no_carry_within_one_point": "No-carry lower bound within 1 pp of native",
    "one_step_gain_retained": "One-step gain retained",
    "mixed_gain_retained": "Mixed-carry gain retained",
}
COVERAGE = (
    ("Native one-step carry evidence", "1 2 3 4 5 6 7 8 9 10", "toy_completion_v1"),
    ("Native propagation evidence (strong)", "1 2 3 4 5 6 9 10", "toy_completion_v1"),
    ("Two- and three-hop pathways", "1 2 3 4 5 6 10", "toy_complex_v1"),
    ("Four-hop pathway", "1 2 3 4 5 10", "toy_complex_v1"),
    ("Four-hop pathway with MLP relay", "2 3 4 5 10", "toy_complex_v1"),
    ("Incoming carry and propagate roles", "1 2 3 4 10", "toy_cross_model_v1"),
    ("Independent local generation", "2 3 4 10", "toy_cross_model_v1"),
    ("Exact connected local function", "4 10", "toy_cross_model_v1"),
    ("Complete four-position component circuit", "", "toy_m4_decisive_v1"),
)


def export_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(row):
    return dict(n=row["n"], native=row["native"]["exact"], intervention=row["edited"]["exact"],
                comparator=row["comparison"]["exact"], delta=row["difference"]["exact"],
                lower=row["ci95"]["exact"][0], upper=row["ci95"]["exact"][1],
                corrected=row["corrected"], corrupted=row["corrupted"],
                comparison_wins=row["comparison_wins"], comparison_losses=row["comparison_losses"])


def historical():
    rows = []

    def add(exp, label, seed, series, *, file="raw/result.json", path=()):
        source = EXPERIMENTS / f"toy_{exp}_v1" / "results" / file
        data = load_json(source)
        for step in path:
            data = data[step]
        for model, comparison, key in series:
            rows.append(dict(stage=label, seed=seed, intervention_label=model,
                             comparator_label=comparison, source=str(source.relative_to(EXPERIMENTS.parent)),
                             **summary(data[key]["carry"])))

    source = EXPERIMENTS / "toy_amplify_v1/results/raw/result.json"
    amp = load_json(source)["comparisons"]["6"]["carry"]
    for a, b, key in (("Shared sender", "Native", "shared"), ("Matched random", "Native", "random_matched"),
                      ("Model-specific candidate", "Native", "candidate_matched"),
                      ("Shared sender", "Matched random", "shared_vs_random_matched"),
                      ("Shared sender", "Model-specific candidate", "shared_vs_candidate_matched")):
        rows.append(dict(stage="Native amplification", seed="M6", intervention_label=a,
                         comparator_label=b, source=str(source.relative_to(EXPERIMENTS.parent)),
                         **summary(amp[key])))
    for mid, seed in zip(("11", "12", "13"), (3001, 3002, 3003), strict=True):
        add("transplant", "Initial transplantation", seed, [
            ("Shared pilot", "Native", "shared"), ("Shared pilot", "Matched random", "shared_vs_random"),
        ], file="job-57613064/summary.json", path=("rows", mid, "confirmation", "comparisons"))
    for seed in (3001, 3002, 3003):
        add("direct_transplant", "Direct M4", seed, [
            ("Connected M4", "Native", "shared"), ("Matched random", "Native", "random"),
            ("Connected M4", "Matched random", "shared_vs_random"),
        ], path=("recipients", str(seed), "confirmation", "connected"))
    add("transplant_verification", "Direct causal retest", 3003, [
        ("Connected M4", "Native", "full"), ("Matched random", "Native", "random"),
        ("Scalar bias", "Native", "bias"),
    ], path=("general",))
    add("recipient_adaptation", "Recipient reconstruction", 3003, [
        ("Recipient factors", "Native", "recipient_vs_native"), ("Direct M4", "Native", "direct_vs_native"),
        ("Matched random", "Native", "random_vs_native"), ("Scalar bias", "Native", "bias_vs_native"),
        ("Recipient factors", "Direct M4", "recipient_vs_direct"),
    ], path=("general",))
    add("donor_guided", "Donor-guided single position", 3003, [
        ("Static adapted", "Native", "static_vs_native"), ("Static adapted", "Direct M4", "static_vs_direct"),
        ("Static adapted", "Adapted random", "static_vs_random_static"),
        ("Static adapted", "Scalar bias", "static_vs_bias"),
    ], path=("modes", "matched", "general"))
    for seed in (3001, 3002, 3003):
        add("transplant_ceiling", "Donor-guided five positions", seed, [
            ("Accepted policy", "Native", "best_vs_native"),
            ("Accepted policy", "Matched direct M4", "best_vs_matched_direct"),
            ("Accepted policy", "Matched random", "best_vs_matched_random"),
            ("Accepted policy", "Matched recipient", "best_vs_matched_recipient"),
        ], file="raw/result.json" if seed == 3003 else f"raw/replication/seed-{seed}/result.json",
            path=("general",))
    add("transplant_robust", "Robust gating", 3003, [
        ("Context policy", "Native", "best_vs_native"), ("Context policy", "Accepted", "best_vs_incumbent"),
        ("Context policy", "Adapted random", "best_vs_random"), ("Context policy", "Recipient", "best_vs_recipient"),
    ], path=("general",))
    return rows


def final_rows(result):
    gen = result["general"]
    pair_rows = [dict(pair=pair, cohort=cohort, **summary(row))
                 for pair, strata in gen.items() for cohort, row in strata.items()]
    arm_rows = []
    for arm in ARMS:
        for cohort, label in COHORTS:
            row = gen[f"{arm}_vs_native" if arm != "native" else "hybrid_vs_native"][cohort]
            metrics = row["native"] if arm == "native" else row["edited"]
            arm_rows.append(dict(arm=arm, cohort=cohort, label=label, n=row["n"], **metrics,
                                 corrected=0 if arm == "native" else row["corrected"],
                                 corrupted=0 if arm == "native" else row["corrupted"],
                                 delta=0. if arm == "native" else row["difference"]["exact"],
                                 lower=0. if arm == "native" else row["ci95"]["exact"][0],
                                 upper=0. if arm == "native" else row["ci95"]["exact"][1]))
    cell_rows = []
    for arm, record in result["matched"]["arms"].items():
        for cell, row in record["cells"].items():
            lo, hi = row["accuracy"]["ci95"]
            cell_rows.append(dict(arm=arm, cell=cell, truth=int(int(cell.split("s")[1]) + int(cell[1]) >= 10),
                                  n=row["n"], correct=row["correct"], predicted_1=row["predicted_1"],
                                  lower=lo, upper=hi, margin=row["margin"]["mean"]))
    match_rows = []
    for arm, record in result["matched"]["contrasts"].items():
        for metric, stats in (("true_propagation", record["true_propagation"]),
                              ("false_carry_sum9", record["false_carry_sum9"]),
                              *((f"interaction_vs_{k}", v) for k, v in record["interaction"].items())):
            match_rows.append(dict(comparator=arm, metric=metric, n=result["matched"]["arms"][arm]["cells"]["c0s9"]["n"], delta=stats["mean"],
                                   lower=stats["ci95"][0], upper=stats["ci95"][1]))
    return arm_rows, pair_rows, cell_rows, match_rows


def inventories():
    for group, files in (
        ("operators", ("toy_transplant_verification_v1", "toy_m4_circuit_v1", "toy_cross_model_v1")),
        ("edges", ("toy_m4_circuit_v1", "toy_cross_model_v1")),
    ):
        rows = []
        for exp in files:
            source = EXPERIMENTS / exp / f"results/{group}.csv"
            with source.open() as raw:
                rows.extend(dict(stage=exp, **row) for row in csv.DictReader(raw))
        export_csv(OUTPUT / f"physical_{group}.csv", rows)


def figures(arms, cells, historical_rows, pairs):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    dest = OUTPUT / "figures"
    dest.mkdir(exist_ok=True)
    styles = {"bbox_inches": "tight", "metadata": {"CreationDate": None, "ModDate": None}}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained")
    for arm in ARMS:
        r = [v for v in arms if v["arm"] == arm]
        ax.plot(range(len(r)), [100 * v["exact"] for v in r], "o-", lw=1.5, ms=5,
                label=LABELS[arm], color=COLORS[arm])
    ax.set(xticks=range(len(COHORTS)), xticklabels=[v[1] for v in COHORTS], ylim=(0, 105),
           ylabel="Exact answer accuracy (%)", title="A   Fresh arithmetic holdout")
    ax.tick_params(axis="x", rotation=30)
    seq = ("c0s9", "c1s9")
    for j, arm in enumerate(ARMS):
        vals = [next(v for v in cells if v["arm"] == arm and v["cell"] == c) for c in seq]
        rates = np.array([r["predicted_1"] / r["n"] for r in vals])
        bounds = np.array([[1-vals[0]["upper"], vals[1]["lower"]],
                           [1-vals[0]["lower"], vals[1]["upper"]]])
        bx.bar(np.arange(2) + .15 * (j-2), rates * 100, width=.14, label=LABELS[arm],
               color=COLORS[arm], yerr=100 * np.maximum(0, np.stack((rates-bounds[0], bounds[1]-rates))), capsize=2)
    ax.grid(axis="y", alpha=.2)
    bx.set(xticks=[0, 1], xticklabels=["False carry", "True carry"], ylim=(0, 112),
           ylabel="Overflow predicted as 1 (%)", title="B   Matched sum-nine contexts")
    bx.legend(loc="upper left", frameon=False)
    fig.savefig(dest / "01_final_holdout.pdf", **styles)
    plt.close(fig)

    series = [v for v in historical_rows if v["comparator_label"] == "Native" and v["intervention_label"] in
              {"Shared sender", "Shared pilot", "Connected M4", "Recipient factors", "Static adapted",
               "Accepted policy", "Context policy"} and (v["seed"] in ("M6", 3003) or
                                                        v["stage"] == "Donor-guided five positions")]
    series.append(dict(**next(v for v in pairs if v["pair"] == "hybrid_vs_native" and v["cohort"] == "carry"),
                       stage="Final hybrid (rejected)", seed=3003))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.2, 5.1), layout="constrained")
    cov = [(v[0], len(v[1].split())) for v in COVERAGE]
    ax.barh(range(len(cov)), [n for _, n in cov], color="#007f70")
    ax.set(yticks=range(len(cov)), yticklabels=[s for s, _ in cov], xlabel="Models with evidence",
           xlim=(0, 10.6), xticks=range(0, 11, 2), title="A   Scope of circuit evidence")
    ax.invert_yaxis()
    for i, (_, n) in enumerate(cov):
        ax.text(n + .15, i, str(n), va="center")
    for i, r in enumerate(series):
        x = 100 * r["delta"]
        col = "#007f70" if r["stage"] == "Donor-guided five positions" else "#576175"
        bx.errorbar(x, i, xerr=[[x-100*r["lower"]], [100*r["upper"]-x]], fmt="o", color=col, capsize=2.5)
    bx.axvline(0, color=".65", lw=.8)
    bx.set(yticks=range(len(series)), yticklabels=[f'{r["stage"]} · {r["seed"]}' for r in series],
           xlabel="Paired change from native (pp)", title="B   Accuracy by experiment and holdout")
    bx.invert_yaxis()
    fig.savefig(dest / "02_evidence_and_interventions.pdf", **styles)
    plt.close(fig)

    circuit_figure(dest / "03_circuit_evidence.pdf", styles)


def circuit_figure(path, styles):
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 7.1), layout="constrained")
    rows = (
        ("A   M4 · digit 5", (
            ("Incoming carry", "E1 · t10 · L2 value\nc844, c731, c680 and partners"),
            ("Transit condition", "E5 · t6 · L2 key\nc942, c680, c731, c348, c141"),
            ("Conditional receiver", "L2 output · t12\nc702, c755, c139, c693, c370, c918"),
            ("MLP relay", "L2 up c475, c713, c837\nL2 gate c846, c837, c475"),
        ), "Independent generation uses separate earlier writes and L2 values, with an extended receiver "
           "(O117, O119, O510 and partners)."),
        ("B   M10 · digit 2", (
            ("Incoming carry", "E1 · t10 · L2 up c1002\nand earlier writes"),
            ("Transit and generation", "E2 · t9 · L2 V c244, L3 V c680\nand distributed partners"),
            ("Conditional receiver", "L3 output · t12\nc139, c702, c693"),
            ("MLP relay", "L3 up c846, c713, c475\nL3 gate c846, c666, c475"),
        ), "The earliest nonlinear combination remains unresolved. The restricted same-layer K/V intervention "
           "did not qualify."),
        ("C   Weak seed 3003 · accepted multi-position intervention", (
            ("Recipient-only gate", "Clean recipient features\nFrozen joint gate · q12–16"),
            ("Live rank-one reads", "Donor-derived read directions\nContrast-aligned writes"),
            ("Attention receiver", "L2 output · q12–16\nc702, c755, c139, c693, c370, c918"),
            ("MLP relay", "L2 up c475, c713, c837\nL2 gate c846, c837, c475"),
        ), "Dotted input links indicate intervention control and fitted interfaces. Omission and replay support "
           "the receiver-to-relay dependency."),
    )
    for i, (ax, (title, labels, note)) in enumerate(zip(axes, rows, strict=True)):
        ax.set(xlim=(0, 1), ylim=(0, 1), title=title)
        ax.title.set_position((0, 1))
        ax.title.set_ha("left")
        ax.axis("off")
        boxes = ((.12, .73), (.12, .35), (.40, .54), (.66, .54), (.90, .54))
        captions = (*labels, ("Output", "Answer digits" if i == 2 else "Overflow digit"))
        for (x, y), (heading, label) in zip(boxes, captions, strict=True):
            ax.text(x, y, heading + "\n" + label, size=8.5, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=.45", fc="#edf6f3", ec="#51887d"))
        for (x1, y1), (x2, y2) in (
            ((.217, .73), (.282, .61)), ((.217, .35), (.282, .46)),
            ((.515, .54), (.567, .54)), ((.747, .54), (.84, .54)),
        ):
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", color="#285d99",
                                         linewidth=1.25, mutation_scale=11,
                                         linestyle=":" if i == 2 and x1 < .3 else "-"))
        ax.text(0, .06, note, size=8, color="#38495a")
    fig.savefig(path, **styles)
    plt.close(fig)


def publish(raw, archive, weak, *, log, storage):
    receipt = verify(raw, archive, weak)
    result = load_json(raw / "result.json")
    arm_rows, pairs, cells, matches = final_rows(result)
    historical_rows = historical()
    coverage = [dict(pathway=title, models=" ".join(f"M{n}" for n in models.split()),
                     count=len(models.split()), stage=stage) for title, models, stage in COVERAGE]
    raw_copy = OUTPUT / "raw"
    raw_copy.mkdir(parents=True, exist_ok=True)
    for path in sorted(raw.iterdir()) + [log, storage]:
        copyfile(path, raw_copy / path.name)
    write(OUTPUT / "verification.json", receipt)
    for name, rows in (
        ("final_cohorts", arm_rows), ("final_paired", pairs), ("final_truth_table", cells),
        ("final_truth_table_paired", matches), ("historical_accuracy", historical_rows),
        ("circuit_coverage", coverage),
    ):
        export_csv(OUTPUT / f"{name}.csv", rows)
    inventories()
    figures(arm_rows, cells, historical_rows, pairs)
    write(DASHBOARD, {"arms": LABELS, "cohorts": arm_rows, "cells": cells, "pairs": pairs,
                      "identity": result["identity"], "checks": [{"key": k, "label": CRITERIA[k], "pass": v}
                                                                 for k, v in result["verdict"]["checks"].items()],
                      "accepted": result["verdict"]["accept"], "coverage": coverage,
                      "matched": matches, "history": historical_rows, "execution_commit": receipt["execution_commit"]})
    manifest = OUTPUT / "SHA256SUMS"
    paths = sorted(p for p in OUTPUT.rglob("*") if p.is_file() and p != manifest) + [DASHBOARD]
    manifest.write_text("".join(f"{sha256(path)}  {path.relative_to(EXPERIMENTS.parent) if path.is_absolute() else path}\n"
                                for path in paths))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("raw", "archive", "weak", "log", "storage"):
        cli.add_argument(f"--{field}", type=Path, required=True)
    args = cli.parse_args()
    publish(args.raw, args.archive, args.weak, log=args.log, storage=args.storage)
