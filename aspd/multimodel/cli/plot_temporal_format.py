"""Plot archived and new Experiment B estimates with explicit contrast scales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, sealed
from aspd.multimodel.v3.temporal_format import CONDITIONS, FIELDS, POINTS

MODEL_LABELS = {"gemma": "Gemma 2", "smol": "SmolLM2", "granite": "Granite 3.3"}


def matrix_plot(panels, title, label, filename):
    peak = max(abs(float(value)) for _, _, _, values in panels for value in values.flat if np.isfinite(value))
    peak = max(peak, 1e-12)
    height = sum(max(2.0, .23 * len(rows) + .8) for _, _, rows, _ in panels)
    fig, axes = plt.subplots(len(panels), 1, figsize=(10.0, height + .8),
                             squeeze=False, layout="constrained")
    for ax, (subtitle, columns, rows, values) in zip(axes[:, 0], panels, strict=True):
        image = ax.imshow(values, cmap="RdBu_r", vmin=-peak, vmax=peak, aspect="auto", interpolation="none")
        ax.set(title=subtitle, xticks=np.arange(len(columns)), xticklabels=columns,
               yticks=np.arange(len(rows)), yticklabels=rows)
        ax.tick_params(length=0)
    fig.colorbar(image, ax=axes[:, 0], shrink=.8, label=label)
    fig.suptitle(title)
    fig.savefig(filename, dpi=200, facecolor="white")
    plt.close(fig)


def plot_legacy(root, output):
    _, _digest = sealed(root)
    data = json.loads((root / "profiles.json").read_text())
    points = ("completed_date", "standard_suffix", "query")
    panels = []
    for model, comparisons in data["comparisons"].items():
        layers = sorted({int(key.split("/")[0][1:]) for key in comparisons})
        values = np.array([[comparisons[f"L{layer}/{point}"]["cross_format_date_identity_advantage"]["mean"]
                            for layer in layers] for point in points])
        panels.append((MODEL_LABELS[model], layers, ("Date completed", "Shared suffix", "Query"), values))
    matrix_plot(panels, "Original Experiment B · held-out cosine contrast",
                "Same date, different format minus different date, same format", output)


def plot_measure(root, output):
    manifest, _ = sealed(root)
    rows = json.loads((root / "summary.json").read_text())
    if manifest["mode"] != "measure":
        raise ValueError("expected sealed representation measurements")
    for model in sorted({r["model"] for r in rows}):
        for field in FIELDS:
            for query_match in ("same", "paraphrased"):
                selected = [r for r in rows if (r["model"], r["field"], r["query_match"]) == (model, field, query_match)]
                if not selected:
                    continue
                layers = sorted({r["layer"] for r in selected})
                bins = {(r["condition"], r["point"], r["layer"]): r for r in selected}
                panels = []
                for metric in ("semantic", "format", "gap"):
                    values, labels = [], []
                    for condition in CONDITIONS:
                        for point in POINTS:
                            if condition == "no_suffix" and point.startswith("suffix"):
                                continue
                            labels.append(f"{condition.replace('_', ' ')} · {point.replace('_', ' ')}")
                            values.append([bins.get((condition, point, layer), {}).get(metric, {}).get("mean", np.nan)
                                           for layer in layers])
                    panels.append((metric.capitalize(), layers, labels, np.asarray(values, dtype=float)))
                matrix_plot(panels, f"{MODEL_LABELS[model]} · {field} · {query_match} query",
                            "Paired cosine difference", output / f"{model}-{field}-{query_match}.png")


def plot_patch(root, output):
    manifest, _ = sealed(root)
    rows = json.loads((root / "summary.json").read_text())
    if manifest["mode"] != "patch":
        raise ValueError("expected sealed activation-patching results")
    sites = {(r["model"], r["field"]): (r["layer"], r["point"]) for r in jsonl(root / "measurements.jsonl")}
    arms = ("cross_format_different_date", "same_format_different_date", "cross_format_same_date", "matched_norm")
    for model in sorted({r["model"] for r in rows}):
        bins = {(r["field"], r["direction"], r["arm"]): r for r in rows if r["model"] == model}
        values = np.array([[bins.get((field, fmt, arm), {}).get("margin_gain", {}).get("mean", np.nan)
                            for arm in arms] for field in FIELDS for fmt in ("day_first", "iso")], dtype=float)
        labels = []
        for field in FIELDS:
            layer, point = sites.get((model, field), ("?", "unavailable"))
            labels.extend(f"{field} · {fmt.replace('_', ' ')} · L{layer} {point.replace('_', ' ')}"
                          for fmt in ("day_first", "iso"))
        matrix_plot([(MODEL_LABELS[model], ("Cross format,\nnew date", "Same format,\nnew date",
                                           "Cross format,\nsame date", "Matched norm"), labels, values)],
                    "Activation patching · recipient format", "Gain in donor-answer margin (nats)", output / f"{model}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("legacy", "measure", "patch"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "legacy":
        if args.output.exists():
            raise FileExistsError(args.output)
        plot_legacy(args.source, args.output)
    else:
        args.output.mkdir(exist_ok=False)
        (plot_measure if args.mode == "measure" else plot_patch)(args.source, args.output)


if __name__ == "__main__":
    main()
