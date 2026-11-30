"""Plot role and wording effects alongside internal candidate and control responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = (
    ("gemma", "Gemma", "gemma.L13.o/7419", "gemma.L15.mlp_down/7417", "#164e80"),
    ("smol", "SmolLM2", "smol.L09.o/7419", "smol.L10.k/1529", "#8a5640"),
    ("granite", "Granite", "granite.L20.o/7419", "granite.L20.mlp_down/7417", "#427563"),
)
WORDING = ("plain", "paraphrase", "cue_conflict")
ARMS = (
    ("opposite_role", "Different role"),
    ("same_role_paraphrase", "Same-role paraphrase"),
    ("matched_norm", "Norm-matched direction"),
)


def data_points(records):
    means = np.array([r["mean"] for r in records])
    intervals = np.array([r["ci95"] for r in records])
    return means, np.maximum(0, np.array([means - intervals[:, 0], intervals[:, 1] - means]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    profile = json.loads((args.summary / "profile.json").read_text())
    exact = json.loads((args.summary / "internal.json").read_text())
    role_index = {(a["component"], a["position"], a["signal"], a["contrast"]): a for a in profile}
    arm_index = {
        (a["model"], a["trace"], a["receiver"], a["role"], a["wording"], a["contrast"]): a
        for a in exact
    }
    fig, (role, *causal) = plt.subplots(1, 4, figsize=(13.5, 3.9), layout="constrained")
    for j, (model, name, source, receiver, color) in enumerate(MODELS):
        shown = [
            role_index[source, "complete", "normalized", "calendar_minus_warehouse/" + wording]
            for wording in WORDING
        ]
        means, uncertainty = data_points(shown)
        role.errorbar(np.arange(3) + (j - 1) * .075, means, yerr=uncertainty,
                      fmt="o", color=color, label=name, capsize=3)
        ax = causal[j]
        for i, (wording, marker) in enumerate((("plain", "o"), ("cue_conflict", "s"))):
            for k, role_name in enumerate(("calendar", "warehouse")):
                selected = [
                    arm_index[model, "o_to_motif", receiver, role_name, wording, label + "/magnitude"]
                    for label, _ in ARMS
                ]
                means, uncertainty = data_points(selected)
                ax.errorbar(np.arange(len(ARMS)) + (i * 2 + k - 1.5) * .11, means,
                            yerr=uncertainty, fmt=marker, color=color if k == 0 else "#69717d",
                            mfc=color if k == 0 else "white", ms=4, capsize=2,
                            label=f"{role_name.title()}, {'plain' if i == 0 else 'shared cue'}")
        ax.set_xticks(range(3), ["Cross-role", "Paraphrase", "Norm"], rotation=28)
        ax.set_title(f"{name} · {receiver.split('.', 1)[1].replace('mlp_down', 'Down')}")
        ax.set_ylabel("Absolute normalized coefficient response")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.15)
    role.set_xticks(range(3), ["Plain", "Paraphrase", "Shared cues"], rotation=27)
    role.axhline(0, color="#526879", linewidth=.7)
    role.set_ylabel("Calendar minus warehouse")
    role.set_title("O/7419 magnitude")
    role.legend(loc="best", frameon=False, fontsize=8)
    handles, labels = causal[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(f"Experiment A  |  {args.label}", fontsize=13)
    fig.savefig(args.output, dpi=165, facecolor="white")


if __name__ == "__main__":
    main()
