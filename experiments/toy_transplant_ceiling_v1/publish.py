"""Export attempted configurations, paired outcomes and the workbench payload."""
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
from experiments.toy_transplant_verification_v1.run import CELLS

from .verify import verify, verify_replication


def paired_table(out, name, variants):
    table(out/name,
          ["run", "arm_minus_comparator", "cohort", "n", "accuracy", "digit_accuracy", "overflow",
           "propagated_digit", "exact_change", "ci95_low", "ci95_high", "corrected", "corrupted", "error_reduction"],
          ((run, key, cohort, row["n"], row["edited"]["exact"], row["edited"]["digits"], row["edited"]["overflow"],
            row["edited"]["propagation"], row["difference"]["exact"], *row["ci95"]["exact"],
            row["corrected"], row["corrupted"], row["relative_error_reduction"])
           for run, block in variants.items() for key, groups in block.items() for cohort,row in groups.items()))


def tables(out, development, runs):
    table(out/"validation_attempts.csv",
          ["round", "candidate", "scope", "mapping", "gate", "strength", "threshold", "scaling",
           "relay_strength", "query_tokens", "arm", "exact_carry", "exact_no_carry"],
          ((round_["round"], p["name"], p["scope"], p["mapping"], p["gate"], p["strength"],
            p["threshold"], p["scaling"], p["relay"], " ".join(map(str,p["positions"])),
            arm, v["carry"], v["no_carry"])
           for round_ in development["rounds"] for trial in round_["attempts"] if (p := trial["plan"])
           for arm,v in trial["scores"].items()))
    paired_table(out, "confirmation.csv", {k:v["general"] for k,v in runs.items()})
    paired_table(out, "prefix_assays.csv", {f"{k}:{a}": rows for k,v in runs.items() for a,rows in v["prefix"].items()})
    table(out/"truth_table.csv", ["run", "arm", "cell", "n", "correct", "predicted_overflow_1",
                                 "mean_margin", "margin_ci95_low", "margin_ci95_high"],
          ((run, a, cell, row["n"], row["correct"], row["predicted_1"], *values(row["margin"]))
           for run,v in runs.items() for a, arm in v["matched"]["arms"].items()
           for cell,row in arm["cells"].items()))
    table(out/"causal.csv", ["run", "dependency", "measure", "mean", "ci95_low", "ci95_high"],
          ((run, edge, measure, *values(estimate)) for run,r in runs.items()
           for edge, block in causal_rows(r["causal"]).items() for measure,estimate in block.items()))


def causal_rows(data):
    rows = {}
    for group, tests in data["omissions"].items():
        rows[group] = {"target_loss": tests["loss_in_target_accuracy"],
                       **{f"omission_off_{k}": v for k,v in tests["interaction"].items()}}
    for edge, tests in data["replay"].items():
        rows[edge] = {"write_above_random": tests["write_change_above_random"],
                      **{f"replay_off_{k}": v for k,v in tests["interaction"].items()}}
    for message, tests in data["message_blocking"].items():
        rows[f"{message}_message"] = {f"blocking_off_{k}": v for k,v in tests.items()}
    return rows


def plot(out, development, diagnostics, runs):
    with PdfPages(out/"figures.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        rounds = development["rounds"]
        for stage in rounds:
            ax.scatter([stage["round"]]*len(stage["attempts"]),
                       [100*r["scores"]["circuit"]["carry"] for r in stage["attempts"]],
                       color="#5a89a5", alpha=.6)
        start = diagnostics["arms"]["previous_static"]["exact"]["carry"]
        ax.plot([0, *[r["round"] for r in rounds]], 100*np.array([start, *[
            r["incumbent_dev"]["carry"] for r in rounds]]),
            "-o", color="#214f57", label="Frozen incumbent")
        ax.axhline(100*diagnostics["arms"]["native"]["exact"]["carry"], color="grey", linestyle="--",
                   label="Native")
        ax.set(xlabel="Development round", ylabel="Exact carry (%)",
               title="Every attempted donor-guided configuration")
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(len(runs), 2, figsize=(10, 4.5*len(runs)),
                                 layout="constrained", squeeze=False)
        for (name, result), (acc, truth) in zip(runs.items(), axes, strict=True):
            cohorts = result["general"]
            arms = ["native", "direct_m4", "previous_static", "best", "matched_random", "matched_recipient"]
            native = cohorts["best_vs_native"]["carry"]["native"]["exact"]
            entries = [native if a == "native" else cohorts[f"{a}_vs_native"]["carry"]["edited"]["exact"]
                       for a in arms]
            acc.bar(np.arange(len(arms)), 100*np.array(entries),
                    color=["#80919a", "#577797", "#356d73", "#096d59", "#a08e76", "#8a6f90"])
            acc.set(xticks=range(len(arms)), xticklabels=[a.replace("_"," ") for a in arms],
                    title=f"{name.title()} exact carry", ylabel="Accuracy (%)")
            acc.tick_params(axis="x", labelrotation=25)
            for arm in ("native", "previous_static", "best", "matched_random"):
                block = result["matched"]["arms"][arm]["cells"]
                truth.plot(range(6), [100*block[c]["predicted_1"]/block[c]["n"] for c in CELLS],
                           "-o", label=arm.replace("_"," "))
            truth.set(xticks=range(6), xticklabels=CELLS, ylabel="Overflow 1 prediction (%)",
                      title="Matched truth table")
            truth.legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)


def dashboard(file, diagnostic, development, runs, lock):
    payload = {"tiers": runs["primary"]["tiers"], "plan": lock["plans"],
               "diagnostic": {k: v for k,v in diagnostic.items() if k not in ("match", "plans")},
               "rounds": [{"round": v["round"], "accepted": v["accepted"], "stalls": v["consecutive_failures"],
                           "incumbent": v["incumbent"]["name"], "carry": v["incumbent_dev"]["carry"],
                           "attempts": len(v["attempts"])} for v in development["rounds"]],
               "runs": {name: {"general": {g: v["carry"] for g,v in r["general"].items()},
                               "matched": r["matched"], "causal": r["causal"],
                               "plan": lock["plans"]["best"], "tiers": r["tiers"], "seed": r["seed"], "budget": r["budget"],
                               "prefix": {mode: {g: v["carry"]["edited"]["exact"] for g,v in comparisons.items()}
                                          for mode, comparisons in r["prefix"].items()}}
                        for name,r in runs.items()}}
    file.write_text(json.dumps(payload, separators=(",", ":"))+"\n")


def publish(args):
    args.out.mkdir()
    raw = args.out/"raw"
    raw.mkdir()
    for p in args.run.iterdir():
        if p.is_file():
            shutil.copy2(p, raw/p.name)
    for p in (args.storage, args.log):
        shutil.copy2(p, raw/p.name)
    verification = verify(raw, args.archive, args.weak_run)
    if args.replication is not None:
        rep_check, _ = verify_replication(raw, args.replication, args.archive, args.weak_run)
        verification["fixed_method_replication"] = rep_check
        target = raw/"replication"
        shutil.copytree(args.replication, target, ignore=shutil.ignore_patterns("*.pyc"))
        if args.replication_log is not None:
            shutil.copy2(args.replication_log, target/"execution.log")
    (args.out/"verification.json").write_text(json.dumps(verification, indent=2)+"\n")
    finalize(args.out, args.dashboard)


def finalize(out, dashboard_path):
    raw = out/"raw"
    development, diagnostic, lock, result = [load_json(raw/f"{x}.json")
                                             for x in ("development", "diagnostics", "freeze", "result")]
    runs = {"primary": result}
    for p in sorted((raw/"replication").glob("seed-*/result.json")):
        measured = load_json(p)
        runs[f"seed_{measured['seed']}"] = measured
    tables(out, development, runs)
    plot(out, development, diagnostic, runs)
    dashboard(dashboard_path, diagnostic, development, runs, lock)
    checksums(out)


def checksums(out):
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(p)}  {p.relative_to(out)}\n" for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "storage", "log", "archive", "weak-run", "out", "dashboard"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--replication", type=Path)
    p.add_argument("--replication-log", type=Path)
    publish(p.parse_args())
