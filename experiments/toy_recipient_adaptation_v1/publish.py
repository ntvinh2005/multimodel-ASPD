"""Export the frozen adaptation measurements and a compact dashboard payload."""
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

from .activation_audit import audit as activation_audit
from .run import CELLS
from .verify import verify

NAMES = {"native": "Native", "direct": "Direct M4", "recipient": "Recipient fit",
         "random": "Matched recipient random", "bias": "Scalar bias"}


def tables(out, fit, lock, result):
    table(out / "general_accuracy.csv",
          ["arm_minus_comparator", "cohort", "n", "exact", "digits", "overflow", "propagated_digit",
           "carry_dependent_digit", "exact_delta", "ci95_low", "ci95_high", "corrected", "corrupted"],
          ((pair, cohort, row["n"], row["edited"]["exact"], row["edited"]["digits"],
            row["edited"]["overflow"], row["edited"]["propagation"], row["edited"]["units_propagation"],
            row["difference"]["exact"], *row["ci95"]["exact"], row["corrected"], row["corrupted"])
           for pair, subsets in result["general"].items() for cohort, row in subsets.items()))
    table(out / "matched_states.csv", ["arm", "state", "n", "measure", "value", "ci95_low", "ci95_high"],
          ((arm, cell, result["n_factorial_tuples"], name, *values(stats))
           for arm, record in result["matched"]["arms"].items() for cell, metrics in record["cells"].items()
           for name, stats in metrics.items()))
    table(out / "matched_contrasts.csv",
          ["recipient_minus", "measure", "n", "value", "ci95_low", "ci95_high"],
          ((control, name, result["n_factorial_tuples"], *values(stats))
           for control, metrics in result["matched"]["comparisons"].items()
           for name, stats in {**{f"interaction_sum9_vs_{off}": row for off, row in metrics["interaction"].items()},
                               "target_overflow": metrics["target_overflow"],
                               "false_generation": metrics["false_generation"]}.items()))
    table(out / "operators.csv", ["role", "layer_zero_based", "matrix", "dictionary_id", "token_zero_based"],
          ((role, *node) for role, nodes in (fit["weak"]["groups"] | {"random": fit["weak"]["random_nodes"]}).items()
           for node in nodes))
    table(out / "causal_roles.csv",
          ["support", "role", "on_loss_logit", "off_leakage_logit", "matched_loss_logit",
           "difference_ci95_low", "difference_ci95_high", "passes_role_check"],
          ((support, role, row["on_loss"], row["off_leakage"], row["matched_loss"],
            *row["versus_matched_ci95"], row["validated"])
           for support, tests in fit["role_checks"].items() for role, row in tests["roles"].items()))
    table(out / "finite_links.csv",
          ["support", "dependency", "write_change", "matched_write_change", "margin_restored", "passes_edge_check"],
          ((support, edge, row["finite_write_change"], row["matched_write_change"],
            row["margin_restored"], row["validated"])
           for support, tests in fit["role_checks"].items() for edge, row in tests["finite_links"].items()))
    table(out / "discovery_curve.csv", ["lambda", "arm", "exact_carry", "exact_no_carry"],
          ((row["lambda"], arm, rates["carry"], rates["no_carry"])
           for row in lock["discovery"] for arm, rates in row.items() if arm != "lambda"))


def plot(out, lock, result):
    with PdfPages(out / "adaptation_curves.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for name, label in NAMES.items():
            if name == "bias":
                continue
            for ax, cohort in zip(axes, ("carry", "no_carry"), strict=True):
                ax.plot([r["lambda"] for r in lock["discovery"]],
                        [100*r[name][cohort] for r in lock["discovery"]], "-o", label=label)
        for ax, title in zip(axes, ("Carry", "No carry"), strict=True):
            ax.axvline(lock["choice"]["lambda"], color="#aaa", linestyle=":")
            ax.set(title=title, xlabel="Common M4 λ", ylabel="Discovery exact answer (%)")
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for name, label in NAMES.items():
            entry = result["matched"]["arms"][name]
            axes[0].plot(range(6), [100*entry["cells"][c]["overflow"]["mean"] for c in CELLS], "-o", label=label)
            mean, lo, hi = np.array([values(entry["carry_response"][s]) for s in ("8", "9", "10")]).T
            axes[1].errorbar([8, 9, 10], mean, yerr=[mean-lo, hi-mean], marker="o", capsize=3, label=label)
        axes[0].set(xticks=range(6), xticklabels=CELLS, ylabel="Holdout correct overflow (%)")
        axes[1].set(xticks=[8, 9, 10], xlabel="Transit sum", ylabel="Incoming carry response (logits)")
        for ax in axes:
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)


def dashboard_data(dashboard, lock, f, result, activation):
    dashboard.write_text(json.dumps({
        "general": {k: {c: {"n": row["n"], "accuracy": row["edited"], "delta": row["difference"]["exact"],
                            "ci95": row["ci95"]["exact"], "corrected": row["corrected"],
                            "corrupted": row["corrupted"]}
                         for c, row in subsets.items()}
                    for k, subsets in result["general"].items() if k.endswith("_vs_native")},
        "recipientComparisons": {k: {"delta": v["carry"]["difference"]["exact"],
                                     "ci95": v["carry"]["ci95"]["exact"]}
                                 for k, v in result["general"].items() if k.startswith("recipient_vs_")},
        "matched": result["matched"],
        "reconstruction": f["reconstruction"] | {"activation_fvu": activation["activation_fvu_continuous"]},
        "roles": {k: {g: v["validated"] for g, v in row["roles"].items()} for k, row in f["role_checks"].items()},
        "finiteLinks": {k: {g: v["validated"] for g, v in row["finite_links"].items()}
                        for k, row in f["role_checks"].items()},
        "strength": lock["choice"]["lambda"], "discoverySafe": lock["choice"]["passes_discovery_no_carry"],
        "bias": lock["bias"], "tuples": result["n_factorial_tuples"], "extend": result["extend"],
        "discovery": lock["discovery"], "normMatch": result["norm_audits"]["general"],
    }, separators=(",", ":")) + "\n")


def export(fit, run, storage, archive, weak_run, out, dashboard):
    out.mkdir()
    raw = out / "raw"
    raw.mkdir()
    for directory in (fit, run):
        for path in sorted(directory.iterdir()):
            if path.is_file():
                shutil.copy2(path, raw / path.name)
    shutil.copy2(storage, raw / "storage_preflight.json")
    verdict = verify(raw, archive)
    (out / "verification.json").write_text(json.dumps(verdict, indent=2) + "\n")
    activation = activation_audit(raw, archive, weak_run)
    (out / "activation_audit.json").write_text(json.dumps(activation, indent=2) + "\n")
    lock, f, result = (load_json(raw / file) for file in ("freeze.json", "fit_receipt.json", "result.json"))
    tables(out, f, lock, result)
    plot(out, lock, result)
    dashboard_data(dashboard, lock, f, result, activation)
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n"
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "run", "storage", "archive", "weak-run", "out", "dashboard"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    export(args.fit, args.run, args.storage, args.archive, args.weak_run, args.out, args.dashboard)
