"""Plot confirmed month retrieval interventions from sealed Experiment B summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from aspd.multimodel.cli.evaluate_temporal_format import sealed  # noqa: E402

MODELS = {"gemma": "Gemma 2", "smol": "SmolLM2", "granite": "Granite 3.3"}
FORMATS = {"day_first": "Day-first recipient", "iso": "ISO recipient"}
CONTRASTS = (
    (
        "cross_format_changed_month vs cross_format_same_month",
        "Changed vs same month patch",
        "#235d8b",
    ),
    ("month_zero vs norm_control", "Month removal vs matched norm", "#b04027"),
)


def forest(summary, output):
    for file in ("native-intervention-summary.json",):
        if not (summary / file).is_file():
            raise ValueError("native confirmation aggregate is unavailable")
    data = json.loads((summary / "native-intervention-summary.json").read_text())
    records = [r for r in data if r["split"] == "heldout" and r["suffix"] == -1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=True, layout="constrained")
    for (fmt, label), ax in zip(FORMATS.items(), axes, strict=True):
        rows = sorted(
            (r for r in records if r["format"] == fmt),
            key=lambda r: (list(MODELS).index(r["model"]), r["layer"], r["head"]),
        )
        labels = []
        for y, row in enumerate(rows):
            labels.append(f"{MODELS[row['model']]} L{row['layer']}H{row['head']}")
            for k, (age, name, color) in enumerate(CONTRASTS):
                interval = row["paired_controls"].get(age)
                if not interval or not interval["n"]:
                    continue
                result = interval["mean"]
                lo, hi = interval["ci95"]
                center = y + (-0.12 if k == 0 else 0.12)
                ax.plot([lo, hi], [center, center], color=color, linewidth=1.45)
                ax.scatter(result, center, color=color, s=26, label=name if y == 0 else None)
        ax.set_yticks(range(len(rows)), labels)
        ax.set_ylim(len(rows) - 0.55, -0.45)
        ax.set_title(label)
        ax.axvline(0, color="#4f4f4f", alpha=0.7, linewidth=0.8)
        ax.grid(axis="x", alpha=0.17)
        ax.set_xlabel("Change in clean-minus-foil margin (logits)")
        for line in ("top", "right"):
            ax.spines[line].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 1.10))
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sealed(args.summary)
    forest(args.summary, args.output)


if __name__ == "__main__":
    main()
