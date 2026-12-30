"""Publish native headroom, intervention curves and paired comparison receipts."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json

from .cases import STRATA

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

LABELS = {
    "no_carry": "No carry",
    "one_step": "One-step",
    "one_hop": "One hop",
    "two_hop": "Two hops",
    "three_hop": "Three hops",
    "four_hop": "Four hops",
    "mixed": "Mixed kill / generate",
    "carry": "Pooled carry",
    "all": "All strata",
}
ARMS = {
    "shared": "Shared sender",
    "candidate": "Local candidate",
    "random_matched": "Matched random",
    "candidate_matched": "Budget-matched local",
    "shared_vs_random_matched": "Shared vs random",
    "shared_vs_candidate_matched": "Shared vs local",
}
COLORS = {
    "shared": "#16796d",
    "candidate": "#ae5e24",
    "random_matched": "#566995",
    "shared_vs_random_matched": "#566995",
    "shared_vs_candidate_matched": "#ae5e24",
}


def csvs(path, data):
    with (path / "native.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "model",
                "category",
                "n",
                "errors",
                "exact",
                "digits",
                "overflow",
                "propagation",
                "units_propagation",
                "correct_d6",
                "correct_d5",
                "correct_d4",
                "correct_d3",
                "correct_d2",
                "correct_d1",
                "propagation_digits",
            ]
        )
        for split in ("discovery", "confirmation"):
            for m, rows in data["native_" + split].items():
                for name, r in rows.items():
                    writer.writerow(
                        [
                            split,
                            m,
                            name,
                            r["n"],
                            r["errors"],
                            *(
                                r["metrics"][k]
                                for k in (
                                    "exact",
                                    "digits",
                                    "overflow",
                                    "propagation",
                                    "units_propagation",
                                )
                            ),
                            *r["per_digit"],
                            r["propagation_digits"],
                        ]
                    )
    with (path / "strength_screen.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "arm",
                "alpha",
                "category",
                "n",
                "errors",
                "exact",
                "digits",
                "overflow",
                "propagation",
            ]
        )
        for m, v in data["screen"].items():
            for arm, measurements in v["discovery"].items():
                for r in measurements:
                    for label, q in {**r["strata"], "carry": r["carry"]}.items():
                        writer.writerow(
                            [
                                m,
                                arm,
                                r["alpha"],
                                label,
                                q["n"],
                                q["errors"],
                                *(
                                    q["metrics"][k]
                                    for k in ("exact", "digits", "overflow", "propagation")
                                ),
                            ]
                        )
    with (path / "confirmation.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "category",
                "arm_or_contrast",
                "n",
                "native_errors",
                "corrected",
                "corrupted",
                "edited_exact",
                "comparison_exact",
                "delta_exact",
                "exact_low95",
                "exact_high95",
                "relative_error_reduction",
                "relative_low95",
                "relative_high95",
                "digit_delta",
                "overflow_delta",
                "propagation_delta",
                "propagation_low95",
                "propagation_high95",
                "units_propagation_delta",
                "wins",
                "losses",
                "holm_p",
            ]
        )
        for m, contexts in data["comparisons"].items():
            for label, arms in contexts.items():
                for arm, r in arms.items():
                    delta = r["difference"]
                    writer.writerow(
                        [
                            m,
                            label,
                            arm,
                            r["n"],
                            r["native_errors"],
                            r["corrected"],
                            r["corrupted"],
                            r["edited"]["exact"],
                            r["comparison"]["exact"],
                            delta["exact"],
                            *r["ci95"]["exact"],
                            r["relative_error_reduction"],
                            *(r["relative_error_reduction_ci95"] or [None, None]),
                            delta["digits"],
                            delta["overflow"],
                            delta["propagation"],
                            *(r["ci95"]["propagation"] or [None, None]),
                            delta["units_propagation"],
                            r["comparison_wins"],
                            r["comparison_losses"],
                            r.get("holm_p"),
                        ]
                    )


def figures(path, data):
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
        models = list(map(str, range(1, 11)))
        counts = np.array(
            [[data["native_confirmation"][m][s]["errors"] for s in STRATA] for m in models]
        )
        image = ax.imshow(np.log1p(counts), cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(STRATA)), [LABELS[s] for s in STRATA], rotation=27, ha="right")
        ax.set_yticks(range(len(models)), [f"M{m}" for m in models])
        ax.set_title("Native exact-answer errors · fresh confirmation", loc="left", fontsize=16)
        ax.set_xlabel(f"{data['n_confirmation']:,} distinct inputs in each cohort")
        for (m, s), v in np.ndenumerate(counts):
            ax.text(
                s,
                m,
                str(v),
                ha="center",
                va="center",
                color="white" if np.log1p(v) > image.norm.vmax * 0.65 else "#192f38",
            )
        pdf.savefig(fig)
        plt.close(fig)
        ids = data["selected"]
        for start in range(0, len(ids), 4):
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
            for index, ax in enumerate(axes.ravel()):
                if start + index >= len(ids):
                    ax.axis("off")
                    continue
                model = ids[start + index]
                screen = data["screen"][str(model)]
                ax.set_title(f"M{model} · discovery carry cohorts", loc="left", fontsize=13)
                for arm, rows in screen["discovery"].items():
                    chosen = sorted(rows, key=lambda r: r["alpha"])
                    ax.plot(
                        [r["alpha"] for r in chosen],
                        [100 * r["carry"]["metrics"]["exact"] for r in chosen],
                        "-o",
                        markersize=4,
                        label=ARMS[arm],
                        color=COLORS[arm],
                    )
                ax.axvline(screen["choices"]["shared"], color="#16796d", alpha=0.3, linestyle="--")
                ax.set_xlabel("Amplification strength α")
                ax.set_ylabel("Exact answer %")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.18)
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
        keys = ("shared", "shared_vs_random_matched", "shared_vs_candidate_matched")
        for pos, k in enumerate(keys):
            coords = []
            means = []
            errors = [[], []]
            for i, m in enumerate(ids):
                row = data["comparisons"][str(m)]["carry"].get(k)
                if row is None:
                    continue
                mu = 100 * row["difference"]["exact"]
                lo, hi = (100 * x for x in row["ci95"]["exact"])
                coords.append(i + (pos - 1) * 0.18)
                means.append(mu)
                errors[0].append(max(0, mu - lo))
                errors[1].append(max(0, hi - mu))
            name = "Shared vs native" if k == "shared" else ARMS[k]
            ax.errorbar(means, coords, xerr=errors, fmt="o", capsize=3, label=name, color=COLORS[k])
        ax.axvline(0, color="#52646c", linewidth=1)
        ax.set_yticks(range(len(ids)), [f"M{m}" for m in ids])
        ax.invert_yaxis()
        ax.set_title("Confirmation contrasts · paired 95% intervals", loc="left", fontsize=16)
        ax.set_xlabel("Exact-answer difference (percentage points)")
        ax.legend()
        ax.grid(axis="x", alpha=0.2)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dashboard", type=Path, required=True)
    a = p.parse_args()
    source = load_json(a.run / "result.json")
    manifest = source["manifest"]
    assert not manifest["smoke"] and manifest["seed"] == 2 and manifest["alpha_one_exact"]
    assert sha256(a.run / "plan.json") == manifest["plan_sha256"]
    plan = load_json(a.run / "plan.json")
    for filename, expected in (plan["discovery_sha256"] | manifest["confirmation_sha256"]).items():
        assert sha256(a.run / filename) == expected
    for k, v in plan["prior_archive_sha256"].items():
        assert sha256(Path(k)) == v
    data = {k: v for k, v in source.items() if k != "manifest"}
    data.update(
        n_discovery=manifest["n_discovery"],
        n_confirmation=manifest["n_confirmation"],
        commit=manifest["commit"],
        labels=LABELS,
        arms=ARMS,
        screen=plan["models"],
        alpha_one_exact=True,
    )
    a.out.mkdir(parents=True, exist_ok=False)
    raw = a.out / "raw"
    raw.mkdir()
    for f in sorted(a.run.iterdir()):
        if f.is_file():
            shutil.copy2(f, raw / f.name)
    (a.out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    dashboard = dict(data)
    dashboard["screen"] = {
        m: {k: r[k] for k in ("choices", "discovery", "native_carry_errors", "local_causal_pass")}
        for m, r in data["screen"].items()
    }
    a.dashboard.write_text(json.dumps(dashboard, separators=(",", ":")) + "\n")
    csvs(a.out, data)
    figures(a.out / "accuracy.pdf", data)


if __name__ == "__main__":
    main()
