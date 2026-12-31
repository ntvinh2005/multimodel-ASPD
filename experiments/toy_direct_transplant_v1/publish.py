"""Export the direct-transplant receipts, tables, strength curves and dashboard data."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json

METRICS = ("exact", "digits", "overflow", "propagation", "carry_dependent")
SCOPES = ("sender", "connected")


def table(path, headings, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(headings)
        writer.writerows(rows)


def export_tables(out, identity, result):
    table(out / "compatibility.csv",
          ["recipient_seed", "donor", "compatible", "different_fields", "missing_slots", "reason"],
          [(seed, donor, row["compatible"], json.dumps(row["architecture_differences"]),
            ";".join(row["missing_layers_by_matrix"]), "exact architecture and token layout"
            if row["compatible"] else "missing homologous donor layer")
           for seed, by_donor in identity["compatibility"].items() for donor, row in by_donor.items()])
    table(out / "operators.csv", ["donor", "role_or_scope", "purpose", "layer_zero_based", "matrix",
                                   "component", "token_zero_based"],
          [(donor, role, "treatment" if donor == "M4" else "compatibility_audit_only", *node)
           for donor, groups in identity["groups"].items() for role, nodes in groups.items()
           for node in nodes]
          + [("M4", scope, "norm_matched_random", *node)
             for scope, nodes in identity["control_nodes"].items() for node in nodes])
    native = [("confirmation", "original M4", key, row["n"], row["errors"],
               *(row["metrics"][k] for k in METRICS)) for key, row in result["reference"].items()]
    native.extend((split, seed, key, row["n"], row["errors"], *(row["metrics"][k] for k in METRICS))
                  for seed, model in result["recipients"].items() for split in ("discovery", "confirmation")
                  for key, row in model[f"native_{split}"].items())
    table(out / "native.csv", ["split", "model", "cohort", "n", "errors", *METRICS], native)
    table(out / "discovery.csv",
          ["seed", "scope", "variant", "lambda", "arm", "cohort", "n", "errors", *METRICS],
          [(seed, row["scope"], row["variant"], row["lambda"], arm, k, r["n"], r["errors"],
            *(r["metrics"][name] for name in METRICS))
           for seed, model in result["recipients"].items() for row in model["discovery"]
           for arm in ("shared", "random") for k, r in row[arm].items()])
    levels = ("shared", "random", "shared_vs_random")
    table(out / "confirmation.csv",
          ["seed", "scope", "variant", "lambda", "primary", "contrast", "cohort",
           "n", "corrected_vs_native", "corrupted_vs_native", "relative_error_reduction",
           "relative_ci_low", "relative_ci_high", "holm_p",
           *[f"{k}_{stat}" for k in METRICS for stat in ("rate", "delta", "low95", "high95")]],
          [(seed, scope, arm["setting"]["variant"], arm["setting"]["lambda"],
            scope == model["selection"]["scope"], contrast, key, r["n"], r["corrected"], r["corrupted"],
            r["relative_error_reduction"], *(r["relative_error_reduction_ci95"] or [None, None]), r.get("holm_p"),
            *[v for k in METRICS for v in (r["edited"][k], r["difference"][k], *(r["ci95"][k] or [None, None]))])
           for seed, model in result["recipients"].items() for scope, arm in model["confirmation"].items()
           for contrast in levels for key, r in arm[contrast].items()])


def plot(out, result):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained", sharex=True)
    colors = {"sender": "#15655a", "connected": "#7d4185"}
    for i, (seed, model) in enumerate(result["recipients"].items()):
        for ax, cohort in zip(axes[:, i], ("carry", "no_carry"), strict=True):
            for scope in SCOPES:
                for variant in ("raw", "normalized"):
                    rows = [r for r in model["discovery"] if r["scope"] == scope and r["variant"] == variant]
                    if not rows:
                        continue
                    for arm in ("shared", "random"):
                        ax.plot([r["lambda"] for r in rows],
                                [100 * r[arm][cohort]["metrics"]["exact"] for r in rows],
                                marker="o" if arm == "shared" else "x", markersize=2,
                                linestyle=("-" if arm == "shared" else ":") if variant == "raw"
                                else ("--" if arm == "shared" else "-."),
                                color=colors[scope], alpha=1 if arm == "shared" else .6,
                                label=f"{scope} · {variant} · {arm}")
            ax.set_title(f"Seed {seed} · {cohort.replace('_', ' ')}", loc="left")
            ax.grid(alpha=.25)
            ax.set_ylabel("Exact answer (%)")
            ax.set_xticks([0, .1, .25, .5, 1])
            ax.set_xlabel("Injection strength λ")
    handles = dict(zip(*reversed(axes[0, 0].get_legend_handles_labels()), strict=True))
    # matplotlib returns separate artist and label lists.
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=4, fontsize=8)
    with PdfPages(out / "accuracy_by_strength.pdf") as pdf:
        pdf.savefig(fig)
    plt.close(fig)


def dashboard_data(result):
    rows = {}
    for seed, row in result["recipients"].items():
        rows[seed] = {k: row[k] for k in ("selection", "success", "native_confirmation")}
        rows[seed]["confirmation"] = {
            scope: {name: ({cohort: {k: r[k] for k in ("edited", "difference", "ci95", "corrected", "corrupted")}
                            for cohort, r in block.items()} if name in ("shared", "random", "shared_vs_random") else block)
                    for name, block in arms.items()}
            for scope, arms in row["confirmation"].items()
        }
        rows[seed]["screen"] = [
            {k: r[k] for k in ("scope", "variant", "lambda")} |
            {arm: {cohort: metric["metrics"]["exact"] for cohort, metric in r[arm].items()}
             for arm in ("shared", "random")}
            for r in row["discovery"]
        ]
    return {"recipients": rows, "reference": result["reference"],
            "successes": result["retention_passes"]}


def export(run, out, dashboard):
    identity = load_json(run / "provenance.json")
    result = load_json(run / "result.json")
    frozen = load_json(run / "frozen.json")
    assert not result["smoke"] and result["lambda_zero_exact"]
    assert sha256(run / "frozen.json") == result["frozen_sha256"]
    assert sha256(run / "provenance.json") == frozen["provenance_sha256"]
    assert sha256(run / "operators.pt") == frozen["operator_sha256"]
    for filename, expected in (frozen["discovery_sha256"] | result["confirmation_sha256"]).items():
        assert sha256(run / filename) == expected
    out.mkdir()
    raw = out / "raw"
    raw.mkdir()
    for path in sorted(run.iterdir()):
        if path.is_file():
            shutil.copy2(path, raw / path.name)
    export_tables(out, identity, result)
    plot(out, result)
    dashboard.write_text(json.dumps(dashboard_data(result), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "out", "dashboard"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    export(a.run, a.out, a.dashboard)
