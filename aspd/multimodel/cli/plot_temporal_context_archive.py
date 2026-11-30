"""Plot archived Experiment A source controls from verified position statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = (
    ("role_calendar", "field_one", "Day in calendar role"),
    ("role_warehouse", "field_one", "Day in warehouse role"),
    ("role_calendar", "source", "Month after day, calendar"),
    ("role_warehouse", "source", "Month after day, warehouse"),
    ("month_only", "source", "Month alone, calendar"),
    ("field_order_reversed", "field_one", "Month before day, code"),
    ("field_order_reversed", "source", "Day after month, code"),
    ("person", "source", "Person name after number"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.positions.read_text())
    lookup = {(r["model"], r["component"], r["condition"], r["position"], r["measure"]): r for r in rows}
    gates = ("gemma.L15.mlp_gate/1117", "gemma.L15.mlp_down/7417", "gemma.L16.v/1529", "gemma.L13.o/7419")
    gate_grid = np.array([
        [lookup["gemma", c, cond, pos, "active"]["mean"] for c in gates] for cond, pos, _ in ARMS
    ])
    fig, (heat, bars) = plt.subplots(
        1, 2, figsize=(11.2, 5.3), gridspec_kw={"width_ratios": (1.0, 1.15)}, layout="constrained"
    )
    heat.imshow(gate_grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    heat.set_yticks(np.arange(len(ARMS)), [name for _, _, name in ARMS])
    heat.set_xticks(range(4), ["MID:1117", "MID:7417", "PRE:1529", "MID:7419"])
    heat.tick_params(axis="x", labelrotation=32)
    heat.set_title("Shared gate support")
    for i in range(gate_grid.shape[0]):
        for j in range(gate_grid.shape[1]):
            value = gate_grid[i, j]
            heat.text(j, i, f"{round(18 * value)}/18", ha="center", va="center",
                      color="white" if value > 0.65 else "#21364d", fontsize=9,
                      fontweight="semibold")
    for model, comp, name, color in (
        ("gemma", "gemma.L13.o/7419", "Gemma", "#164e80"),
        ("smol", "smol.L09.o/7419", "SmolLM2", "#8a5640"),
        ("granite", "granite.L20.o/7419", "Granite", "#427563"),
    ):
        data = [lookup[model, comp, c, p, "normalized"] for c, p, _ in ARMS]
        center = np.array([x["mean"] for x in data])
        ci = np.array([x["ci95"] for x in data])
        offset = {"gemma": -.24, "smol": 0, "granite": .24}[model]
        bars.barh(np.arange(len(ARMS)) + offset, center, height=.22, label=name, color=color,
                  xerr=np.maximum(0, np.array([center - ci[:, 0], ci[:, 1] - center])),
                  error_kw={"linewidth": 1, "capsize": 2})
    bars.set_yticks([])
    bars.set_ylim(len(ARMS) - .5, -.5)
    bars.set_xlabel(r"Normalized O/7419 rank-one magnitude")
    bars.set_title("O/7419 at the same aligned positions")
    bars.legend(frameon=False, loc="lower right")
    bars.spines[["top", "right", "left"]].set_visible(False)
    bars.grid(axis="x", alpha=.2)
    fig.suptitle("Experiment A  |  Archive position controls")
    fig.savefig(args.output, dpi=175, facecolor="white")


if __name__ == "__main__":
    main()
