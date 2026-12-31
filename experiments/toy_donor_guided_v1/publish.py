"""Package raw evidence and render the donor-guided tables, plots and dashboard data."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_transplant_verification_v1.publish import table, values

from .fit import BANKS, CONTEXTS
from .run import ARMS, CELLS, MODES
from .verify import audit

NAMES = {"native": "Native", "direct": "Direct M4", "static": "Adapted static",
         "gated": "Adapted learned gate", "recipient": "Recipient ASPD",
         "random_static": "Adapted random static", "random_gated": "Adapted random gated",
         "direct_reference": "Direct M4 λ=0.10", "bias": "Scalar bias"}


def median(rows, key):
    use = [x[key] for x in rows if x[key] is not None]
    return float(np.median(use)) if use else None


def interface_metrics(metrics, groups):
    role_of = {(layer, matrix, pos): name for name, nodes in groups.items() for layer, matrix, _, pos in nodes}
    rows, writes = metrics["read_and_gate"], metrics["write"]
    summary = {}
    for bank in BANKS:
        summary[bank] = {}
        for context in (*CONTEXTS, "all"):
            summary[bank][context] = {}
            for group in (*groups, "all"):
                select = [r for r in rows if r["bank"] == bank and r["context"] == context
                          and (group == "all" or role_of[tuple(r["slot"])] == group)]
                gates = [r["gate"] for r in select]
                n = sum(x["n"] for x in gates)
                npos = sum(x["positive"] for x in gates)
                npred = sum(x["predicted_positive"] for x in gates)
                tp = sum(round(x["predicted_positive"] * (x["precision"] or 0.)) for x in gates)
                summary[bank][context][group] = {
                    "operators": len(select), "median_read_fvu": median([x["read"] for x in select], "fvu"),
                    "median_unadapted_read_fvu": median([x["unadapted_read"] for x in select], "fvu"),
                    "median_read_correlation": median([x["read"] for x in select], "correlation"),
                    "median_active_read_fvu": median([x["active_read"] for x in select if x["active_read"]], "fvu"),
                    "gate_agreement": sum(x["agreement"]*x["n"] for x in gates)/n,
                    "gate_majority_agreement": sum(x["majority_agreement"]*x["n"] for x in gates)/n,
                    "gate_precision": tp/npred if npred else None, "gate_recall": tp/npos if npos else None,
                    "gate_positives": npos, "gate_predicted": npred, "gate_total": n}
    summary["write"] = {c: {k: median([r[k] for r in writes if r["context"] == c], "fvu")
                            for k in ("aligned", "centered_identity")} for c in (*CONTEXTS, "all")}
    return summary


def tables(out, metrics, fit, result, lock):
    table(out / "read_gate_metrics.csv",
          ["bank", "layer", "matrix", "token", "component", "context", "n", "read_rmse", "read_fvu",
           "read_correlation", "unadapted_read_fvu", "active_read_fvu", "gate_precision", "gate_recall",
           "gate_agreement", "gate_majority", "positive", "predicted_positive"],
          ((r["bank"], *r["slot"], r["component"], r["context"], r["read"]["n"], r["read"]["rmse"],
            r["read"]["fvu"], r["read"]["correlation"], r["unadapted_read"]["fvu"],
            r["active_read"]["fvu"] if r["active_read"] else None, r["gate"]["precision"],
            r["gate"]["recall"], r["gate"]["agreement"], r["gate"]["majority_agreement"],
            r["gate"]["positive"], r["gate"]["predicted_positive"]) for r in metrics["read_and_gate"]))
    table(out / "write_alignment.csv",
          ["layer", "matrix", "token", "context", "sequences", "aligned_rmse", "aligned_fvu", "identity_fvu"],
          ((*r["slot"], r["context"], r["sequences"], r["aligned"]["rmse"], r["aligned"]["fvu"],
             r["centered_identity"]["fvu"]) for r in metrics["write"]))
    table(out / "operators.csv", ["group", "layer", "matrix", "component", "token"],
          ((g, *n) for g, ns in (fit["weak"]["groups"] | {"random": fit["weak"]["random_nodes"]}).items()
           for n in ns))
    table(out / "general_accuracy.csv",
          ["mode", "arm_minus_comparator", "cohort", "n", "exact", "digit", "overflow", "propagated_digit",
           "corrected", "corrupted", "relative_error_reduction", "exact_delta", "ci95_low", "ci95_high"],
          ((mode, pair, cohort, row["n"], row["edited"]["exact"], row["edited"]["digits"],
            row["edited"]["overflow"], row["edited"]["propagation"], row["corrected"], row["corrupted"],
            row["relative_error_reduction"], row["difference"]["exact"], *row["ci95"]["exact"])
           for mode, block in result["modes"].items() for pair, cohorts in block["general"].items()
           for cohort, row in cohorts.items()))
    table(out / "matched_states.csv", ["mode", "arm", "state", "n", "measure", "value", "ci95_low", "ci95_high"],
          ((mode, a, cell, result["n_factorial_tuples"], k, *values(v))
           for mode, block in result["modes"].items() for a, record in block["matched"]["arms"].items()
           for cell, measurements in record["cells"].items() for k, v in measurements.items()))
    table(out / "matched_contrasts.csv",
          ["mode", "selected_minus", "measure", "n", "value", "ci95_low", "ci95_high"],
          ((mode, a, name, result["n_factorial_tuples"], *values(stats))
           for mode, block in result["modes"].items() for a, row in block["matched"]["comparisons"].items()
           for name, stats in ({"target_overflow": row["target_overflow"], "false_generation": row["false_generation"]}
                               | {f"interaction_{off}": v for off, v in row["interaction"].items()}).items()))
    table(out / "discovery_curve.csv", ["mode", "lambda", "arm", "exact_carry", "exact_no_carry"],
          ((mode, row["lambda"], arm, rates["carry"], rates["no_carry"])
           for mode, cfg in lock["modes"].items() for row in cfg["discovery"]
           for arm, rates in row.items() if arm != "lambda"))


def causal_tables(out, result):
    table(out / "group_omissions.csv",
          ["mode", "omitted", "carry_exact", "full_only_correct", "omitted_only_correct",
           "target_full_minus_omitted", "ci95_low", "ci95_high",
           "interaction_vs_8", "interaction_vs_8_low", "interaction_vs_8_high",
           "interaction_vs_10", "interaction_vs_10_low", "interaction_vs_10_high"],
          ((mode, group, row["exact_carry"], row["full_only_carry"], row["omitted_only_carry"],
            *values(row["full_minus_omitted_target"]),
            *values(row["full_minus_omitted_interaction"]["8"]),
            *values(row["full_minus_omitted_interaction"]["10"]))
           for mode, block in result["modes"].items()
           for group, row in block.get("causal", {}).get("group_omissions", {}).items()))
    table(out / "finite_replay.csv",
          ["mode", "dependency", "write_change_minus_random", "write_ci95_low", "write_ci95_high",
           "replay_interaction_vs_8", "replay_interaction_vs_8_low", "replay_interaction_vs_8_high",
           "replay_interaction_vs_10", "replay_interaction_vs_10_low", "replay_interaction_vs_10_high"],
          ((mode, edge, *values(row["child_write_change_minus_random"]),
            *values(row["replay_interaction"]["8"]), *values(row["replay_interaction"]["10"]))
           for mode, block in result["modes"].items()
           for edge, row in block.get("causal", {}).get("dependencies", {}).items()))


def plot(out, result, lock):
    colors = plt.get_cmap("tab10")
    with PdfPages(out / "curves.pdf") as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
        for mode, panels in zip(MODES, axes, strict=True):
            for ax, cohort in zip(panels, ("carry", "no_carry"), strict=True):
                rows = lock["modes"][mode]["discovery"]
                for i, name in enumerate(k for k in NAMES if k not in ("direct_reference", "bias")):
                    ax.plot([r["lambda"] for r in rows], [100*r[name][cohort] for r in rows],
                            "-o", color=colors(i), label=NAMES[name], markersize=3)
                ax.axvline(lock["modes"][mode]["choice"]["lambda"], color="#919191", linestyle=":")
                ax.set(title=f"{mode.title()} · {cohort.replace('_', ' ')}",
                       xlabel="Intervention strength λ", ylabel="Discovery exact answer (%)")
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8, ncol=2)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
        for mode, (left, right) in zip(MODES, axes, strict=True):
            selected = result["modes"][mode]["choice"]["treatment"]
            chosen = ("native", "direct", selected, f"random_{selected}", "bias")
            for i, arm in enumerate(chosen):
                rows = result["modes"][mode]["matched"]["arms"][arm]
                left.plot(range(6), [100*rows["cells"][c]["overflow"]["mean"] for c in CELLS],
                          "-o", color=colors(i), label=NAMES[arm], markersize=3)
                center, lo, hi = np.array([values(rows["response"][s]) for s in ("8", "9", "10")]).T
                right.errorbar([8, 9, 10], center, yerr=[center-lo, hi-center], color=colors(i),
                               marker="o", capsize=2, label=NAMES[arm])
            left.set(title=mode.title(), xticks=range(6), xticklabels=CELLS, ylabel="Correct overflow (%)")
            right.set(title=mode.title(), xticks=[8,9,10], xlabel="Transit sum",
                      ylabel="Incoming-carry response (logits)")
            left.legend(fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)


def dashboard_data(out, result, lock, summary):
    payload = {"tuples": result["n_factorial_tuples"], "interface": summary,
               "transfer": result["complete_mechanism_transfer_supported"], "modes": {}}
    for mode, block in result["modes"].items():
        arm = block["choice"]["treatment"]
        payload["modes"][mode] = {"choice": block["choice"], "discovery": lock["modes"][mode]["discovery"],
            "bias": lock["modes"][mode]["bias"], "budget": block["budgets"]["general"], "decision": block["decision"],
            "general": {a: {k: {"n": row["n"], "exact": row["edited"]["exact"],
                                "delta": row["difference"]["exact"], "ci95": row["ci95"]["exact"],
                                "corrected": row["corrected"], "corrupted": row["corrupted"]}
                            for k,row in block["general"][f"{a}_vs_native"].items()} for a in ARMS},
            "carry_contrasts": {a: {"delta": block["general"][f"{arm}_vs_{a}"]["carry"]["difference"]["exact"],
                                   "ci95": block["general"][f"{arm}_vs_{a}"]["carry"]["ci95"]["exact"]}
                                for a in ARMS if a != arm},
            "matched": block["matched"], "causal": block.get("causal")}
    out.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


def publish(args):
    args.out.mkdir()
    raw = args.out / "raw"
    raw.mkdir()
    for directory in (args.fit, args.run):
        for p in sorted(directory.iterdir()):
            if p.is_file():
                shutil.copy2(p, raw / p.name)
    shutil.copy2(args.storage, raw / "storage_preflight.json")
    verdict = audit(raw, args.archive, args.weak_run)
    (args.out / "verification.json").write_text(json.dumps(verdict, indent=2) + "\n")
    fit, metrics, lock, run = (load_json(raw / name) for name in
        ("fit_receipt.json", "calibration_metrics.json", "freeze.json", "result.json"))
    summary = interface_metrics(metrics, fit["weak"]["groups"])
    (args.out / "interface_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    tables(args.out, metrics, fit, run, lock)
    causal_tables(args.out, run)
    plot(args.out, run, lock)
    dashboard_data(args.dashboard, run, lock, summary)
    (args.out / "SHA256SUMS").write_text("".join(
        f"{sha256(p)}  {p.relative_to(args.out)}\n" for p in sorted(args.out.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "run", "storage", "archive", "weak-run", "out", "dashboard"):
        p.add_argument(f"--{key}", type=Path, required=True)
    publish(p.parse_args())
