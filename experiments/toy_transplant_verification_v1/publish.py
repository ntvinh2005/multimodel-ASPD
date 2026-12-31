"""Export matched-state, circuit-removal and general arithmetic measurements."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.metrics import paired
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json

from .run import ARMS, CELLS, GROUPS

NAMES = {"native": "Native", "full": "M4 circuit", "random": "Matched random", "bias": "Scalar bias"}
COLORS = {"native": "#5c6066", "full": "#08766b", "random": "#5965a8", "bias": "#af551d"}


def table(path, headings, data):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(headings)
        writer.writerows(data)


def values(row):
    return (row["mean"], *row["ci95"])


def tables(out, result, lock):
    arms = result["factorial"]["arms"]
    pairs = result["factorial"]["comparisons"]
    table(out / "matched_cells.csv", ["arm", "cell", "n", "measure", "mean", "ci95_low", "ci95_high"],
          ((arm, cell, result["n_tuples"], metric, *values(value))
           for arm, row in arms.items() for cell, stats in row["cells"].items()
           for metric, value in stats.items() if value is not None))
    table(out / "interactions.csv", ["first_minus_second", "off_sum", "n_tuples",
                                     "interaction_logit_delta", "ci95_low", "ci95_high"],
          ((pair, off, result["n_tuples"], *values(metric))
           for pair, row in pairs.items() for off, metric in row["interaction"].items()))
    table(out / "general_accuracy.csv",
          ["arm", "cohort", "n", "corrected", "corrupted", "false_generate", "true_zero",
           "exact", "exact_delta", "exact_low", "exact_high", "overflow", "propagated_digit",
           "carry_dependent_digit"],
          ((arm, cohort, row["n"], row["corrected"], row["corrupted"],
            row["false_generation"]["predicted_one"], row["false_generation"]["true_zero"],
            row["edited"]["exact"], row["difference"]["exact"], *row["ci95"]["exact"],
            row["edited"]["overflow"], row["edited"]["propagation"], row["edited"]["units_propagation"])
           for arm, groups in result["general"].items() for cohort, row in groups.items()))
    table(out / "finite_receiver_reads.csv",
          ["omitted_group", "layer_zero_based", "matrix", "token_zero_based", "receiver_component",
           "cell", "full_minus_omitted_read", "ci95_low", "ci95_high"],
          ((group, layer, matrix, token, idx, cell, *values(stats))
           for group, rows in result["factorial"]["finite_receiver_reads"].items()
           for (layer, matrix, idx, token), row in zip(lock["receipt"]["groups"]["receiver"], rows, strict=True)
           for cell, stats in row.items()))
    table(out / "operators.csv", ["role", "layer_zero_based", "matrix", "component_id", "token_zero_based"],
          [(g, *n) for g in GROUPS for n in lock["receipt"]["groups"][g]]
          + [("matched_random", *n) for n in lock["receipt"]["random_nodes"]])


def general_contrasts(run, out):
    """Compare arms directly on the already sealed general predictions."""
    with np.load(run / "general_inputs.npz", allow_pickle=False) as saved:
        case = dict(saved)
    category = case["category"]
    strata = {name: category == i for i, name in enumerate(STRATA)}
    strata["carry"] = category > 0
    rows = []
    with np.load(run / "general_predictions.npz", allow_pickle=False) as pred:
        full, native = pred["full_digits"], pred["native_digits"]
        for arm in ARMS:
            if arm == "full":
                continue
            for name, mask in strata.items():
                row = paired(full[mask], native[mask], pred[f"{arm}_digits"][mask],
                             case["truth"][mask], case["prop"][mask], case["dependent"][mask], category[mask])
                rows.append((arm, name, row["n"], row["comparison_wins"], row["comparison_losses"],
                             row["difference"]["exact"], *row["ci95"]["exact"]))
    table(out / "general_full_contrasts.csv",
          ["full_minus", "cohort", "n", "first_only_correct", "second_only_correct",
           "exact_delta", "ci95_low", "ci95_high"], rows)


def plot(out, result):
    f = result["factorial"]
    with PdfPages(out / "causal_verification.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), layout="constrained")
        for name, label in NAMES.items():
            rows = f["arms"][name]["cells"]
            axes[0].plot(range(6), [100 * rows[c]["overflow"]["mean"] for c in CELLS],
                         "-o", color=COLORS[name], label=label, markersize=4)
            responses = f["arms"][name]["carry_response"]
            center, lower, upper = np.array([values(responses[x]) for x in ("8","9","10")]).T
            axes[1].errorbar([8, 9, 10], center, yerr=[center-lower, upper-center],
                             color=COLORS[name], marker="o", capsize=3, label=label)
        axes[0].set(xticks=range(6), xticklabels=CELLS, title="Exact overflow by matched state",
                    ylabel="Correct overflow (%)", xlabel="Incoming carry c and transit sum s")
        axes[1].set(xticks=[8,9,10], title="Incoming-carry response", ylabel="Marginal effect on logit 1 − 0",
                    xlabel="Transit sum")
        axes[0].legend(loc="lower left", fontsize=8)
        for ax in axes:
            ax.grid(alpha=.2)
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        controls = ["native", "random", "bias", *(f"without_{g}" for g in GROUPS)]
        for j, off in enumerate(("8", "10")):
            center, lo, hi = np.array([values(f["comparisons"][f"full_vs_{k}"]["interaction"][off])
                                       for k in controls]).T
            ax.errorbar(center, np.arange(len(controls)) + (j-.5)*.26,
                        xerr=[center-lo, hi-center], marker="o", linestyle="none",
                        label=f"Sum 9 versus {off}", capsize=3)
        ax.axvline(0, color="#8d969c")
        ax.set(yticks=range(len(controls)), yticklabels=[x.replace("_", " ") for x in controls],
               xlabel="Change in matched interaction (logits)", title="Full injection minus each comparison")
        ax.invert_yaxis()
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)


def export(run, out, dashboard):
    lock = load_json(run / "frozen.json")
    result = load_json(run / "result.json")
    assert not result["smoke"]
    assert sha256(run / "frozen.json") == result["frozen_sha256"]
    for filename, expected in (lock["calibration_sha256"] | result["holdout_sha256"]).items():
        assert sha256(run / filename) == expected
    out.mkdir()
    raw = out / "raw"
    raw.mkdir()
    for path in sorted(run.iterdir()):
        if path.is_file():
            shutil.copy2(path, raw / path.name)
    tables(out, result, lock)
    general_contrasts(run, out)
    plot(out, result)
    dashboard.write_text(json.dumps({
        "outcome": result["decision"]["outcome"], "bias": lock["bias"], "tuples": result["n_tuples"],
        "arms": result["factorial"]["arms"], "comparisons": result["factorial"]["comparisons"],
        "carry": {arm: groups["carry"] for arm, groups in result["general"].items()},
        "finite": result["decision"]["finite_target_receiver_reads"],
    }, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "out", "dashboard"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    export(args.run, args.out, args.dashboard)
