"""Plot within-model month directions and the corresponding causal effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from aspd.multimodel.cli.evaluate_temporal_convergence import HEADS  # noqa: E402
from aspd.multimodel.cli.evaluate_temporal_format import sealed  # noqa: E402

NAMES = {"gemma": "Gemma 2", "smol": "SmolLM2", "granite": "Granite 3.3"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sealed(a.source)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    for j, (model, (layer, head)) in enumerate(HEADS.items()):
        path = a.source / f"{model}-confirmation"
        profile = json.loads(path.with_name(path.name + "-profile.json").read_text())
        summary = json.loads(path.with_name(path.name + "-summary.json").read_text())
        top, bottom = axes[0, j], axes[1, j]
        curves = profile["states"]["month_direction_cos"]
        for col, title, color in (
            (1, "Month span", "#235d88"),
            (2, "Date completion", "#a0482c"),
            (3, "Query", "#337251"),
        ):
            top.plot([x[col] for x in curves], label=title, color=color)
        top.axvline(layer, color="#555555", linewidth=0.8, linestyle=":")
        top.set_title(f"{NAMES[model]} · L{layer} H{head}")
        top.set_ylim(-0.25, 1.02)
        top.set_xlabel("Native decoder layer")
        if j == 0:
            top.set_ylabel("Cross-format month-direction cosine")
            bottom.set_ylabel("Signed message transfer fraction")
        for f, color, marker in (("day_first", "#235d88", "o"), ("iso", "#a0482c", "s")):
            rows = [r for r in summary if r["format"] == f and r["mode"] in ("span", "message")]
            for k, row in enumerate(rows):
                s = row["comparisons"]["message_fraction"]["cross_changed"]
                lo, hi = s["ci95"]
                x = row["source_layer"] + (-0.18 if f == "day_first" else 0.18)
                bottom.plot([x, x], [lo, hi], color=color, linewidth=1.15)
                bottom.scatter(
                    x,
                    s["mean"],
                    label=("Day-first" if f == "day_first" else "ISO") if k == 0 else None,
                    c=color,
                    marker=marker,
                    s=25,
                )
        if model == "granite":
            for f, color in (("day_first", "#235d88"), ("iso", "#a0482c")):
                row = next(
                    r
                    for r in summary
                    if (r["format"], r["source_layer"], r["mode"]) == (f, layer - 1, "last")
                )
                result = row["comparisons"]["message_fraction"]["cross_changed"]
                x = layer - 1 + (-0.30 if f == "day_first" else 0.30)
                bottom.plot([x, x], result["ci95"], color=color, linewidth=1.15)
                bottom.scatter(
                    x,
                    result["mean"],
                    color=color,
                    marker="D",
                    s=47,
                    facecolors="white",
                    label="Final-token edit" if f == "day_first" else None,
                )
            bottom.legend(frameon=False, fontsize=8)
        bottom.set_ylim(-0.05, 1.2)
        bottom.axhline(0, color="#555555", linewidth=0.8)
        bottom.axvline(layer, color="#555555", linewidth=0.8, linestyle=":")
        bottom.set_xlabel("Edited source layer")
        for ax in (top, bottom):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.12)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.savefig(a.output, dpi=175, facecolor="white")


if __name__ == "__main__":
    main()
