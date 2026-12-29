"""Package the frozen E5 component test, exact predictions and physical diagrams."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_shared_v1.export import archive_json

from .run import PAST, TOKEN

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TERMS = {
    "unselected_independent": "Unselected fixed-gate writes",
    "joint_donor_context": "Joint-donor read context",
    "donor_gate_support": "Donor gate support",
    "differential_reconstruction": "Differential reconstruction",
}
INTERVENTIONS = {
    "original": "Archived circuit",
    "extension": "Compact E5 extension",
    "native_independent_on_circuit": "Native single-E5 donor K/V",
    "all_independent_frozen": "All frozen writes · single-E5 donor",
    "all_joint_frozen": "All frozen writes · joint donor",
    "all_joint_donor_support": "All joint writes · joint donor support",
    "native_joint_on_clean": "Native joint K/V · clean recipient",
    "native_joint_on_circuit": "Native joint K/V · archived edits",
    "receiver_block": "Extension with original query reads restored",
    "native_lesion": "Native lesion of added operators",
    "restore": "Restore query receiver after native lesion",
}


def label(node):
    layer, matrix, idx, token = node
    return f"L{layer + 1} {matrix} c{idx} @ {token}"


def figures(destination, result):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(destination) as pdf:
        fig, ax = plt.subplots(figsize=(13.5, 7.4))
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(0.025, 0.966, "M4 · decisive E5 → overflow query", fontsize=20, weight="bold")
        verdict = "Confirmation passed" if result["passes"] else "Extension failed confirmation"
        ax.text(0.025, 0.908, verdict, fontsize=12)
        x_positions = (0.03, 0.325, 0.62)
        columns = (
            ("Established E5 L2 keys", result["archived"]["k_proj"], True),
            ("Established E5 L2 values", result["archived"]["v_proj"], True),
            ("Sealed E5 additions", result["selected"], result["passes"]),
        )
        for x, (title, nodes, passed) in zip(x_positions, columns, strict=True):
            ax.text(x, 0.84, title, fontsize=12, weight="bold")
            text = "\n".join(label(n) for n in nodes) or "No nominated operator"
            ax.text(
                x,
                0.805,
                text,
                va="top",
                fontsize=10,
                family="monospace",
                linespacing=1.28,
                bbox=dict(
                    boxstyle="round,pad=.6",
                    facecolor="#e7f3ed" if passed else "#fff2d9",
                    edgecolor="#688d7f",
                    linestyle="-" if passed else "--",
                ),
            )
        ax.text(0.04, 0.42, "E5 token 6", fontsize=11, weight="bold")
        ax.text(0.30, 0.42, "Native L2 attention", fontsize=11, weight="bold")
        ax.text(0.58, 0.42, "L2 query O and MLP relay", fontsize=11, weight="bold")
        ax.text(0.86, 0.42, "Overflow", fontsize=11, weight="bold")
        for start, end in ((0.145, 0.28), (0.46, 0.56), (0.79, 0.85)):
            ax.annotate(
                "", (end, 0.425), (start, 0.425), arrowprops=dict(arrowstyle="->", color="#477568")
            )
        ax.text(
            0.04,
            0.34,
            "Receiver · O " + ", ".join(str(n[2]) for n in result["receiver"]),
            fontsize=10,
        )
        ax.text(
            0.04,
            0.28,
            "Query token 12 · "
            + ", ".join(f"{n[1].replace('_proj', '')} c{n[2]}" for n in result["relay"]),
            fontsize=10,
        )
        exact = result["totals"]
        ax.text(
            0.04,
            0.175,
            f"Exact digits on {result['n']} fresh hard cases. Archived {exact['original']} · "
            f"extension {exact['extension']} · native joint K/V replay {exact['native_joint_on_circuit']}.",
            fontsize=10,
        )
        ax.text(
            0.04,
            0.12,
            "Native replay supplies the oracle-localized physical write from the joint donor.",
            fontsize=10,
        )
        ax.text(
            0.04,
            0.07,
            "Operator labels use one-based layers and zero-based token positions.",
            fontsize=9,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(
            1, 2, figsize=(14, 6.8), layout="constrained", gridspec_kw={"width_ratios": [1.22, 1]}
        )
        ax, q = axes
        cases = [result["totals"][k] for k in INTERVENTIONS]
        names = list(INTERVENTIONS.values())
        y = np.arange(len(names))
        ax.barh(
            y,
            np.array(cases) / result["n"],
            color=[
                "#438b7a" if k in ("original", "extension") else "#849cb4" for k in INTERVENTIONS
            ],
        )
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.13)
        ax.set_xlabel("Exact overflow fraction")
        for i, n in enumerate(cases):
            ax.text(n / result["n"] + 0.013, i, f"{n}/{result['n']}", va="center", fontsize=9)
        ax.set_title("Paired confirmation", loc="left")
        indices = np.arange(len(TERMS))
        parts = result["confirmation_gap"]
        for m, offset, color in (("k_proj", -0.17, "#2f7669"), ("v_proj", 0.17, "#869db4")):
            values = [100 * parts[m]["terms"][t]["signed_energy_share"] for t in TERMS]
            q.barh(indices + offset, values, 0.3, label=m.replace("_proj", "").upper(), color=color)
        q.set_yticks(indices, list(TERMS.values()))
        q.invert_yaxis()
        q.axvline(0, color="#425b55", linewidth=0.8)
        q.set_xlabel("Signed share of physical discrepancy (%)")
        q.set_title("E5 K/V residual accounting", loc="left")
        q.legend()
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
    assert manifest["seed"] == 2 and manifest["device"] == "cpu" and not manifest["smoke"]
    assert sha256(a.run / "inputs.json") == manifest["inputs_sha256"]
    assert sha256(a.run / "plan.json") == manifest["plan_sha256"]
    plan = load_json(a.run / "plan.json")
    assert plan["base"] == sha256(PAST / "global/plan.json.gz")
    assert source["selected"] == plan["selected"]
    prior = load_json(PAST / "global/plan.json.gz")
    archived = prior["plans"]["5"]
    data = {key: value for key, value in source.items() if key != "manifest"}
    data.update(
        n=sum(r["n"] for r in data["contexts"]),
        totals={
            k: sum(r["exact"][k] for r in data["contexts"]) for k in data["contexts"][0]["exact"]
        },
        archived={
            matrix: [
                n
                for n in archived["keys"] + archived["generate"]
                if n[1] == matrix and n[3] == TOKEN
            ]
            for matrix in ("k_proj", "v_proj")
        },
        receiver=prior["path"]["R"],
        relay=prior["path"]["relay"],
        finite_edges=[],
    )
    for index, observed in enumerate(data["contexts"]):
        raw = load_json(a.run / f"cell_{index:02d}.json")
        assert raw["exact"] == observed["exact"]
        for entry in raw["edges"]:
            vector = np.array(entry["finite"])
            data["finite_edges"].append(
                dict(
                    source=entry["source"],
                    target=entry["target"],
                    state=observed["states"],
                    carry=observed["carry"],
                    first_order=float(np.mean(entry["equation27"])),
                    n=len(vector),
                    finite=summary(vector, draws(np.ones(len(vector)))),
                )
            )
    a.out.mkdir(parents=True, exist_ok=False)
    archive_json(a.run, a.out / "raw")
    if data["passes"]:
        archive_json(a.run / "all_states", a.out / "all_states")
        data["full_state_result"] = load_json(a.run / "all_states/result.json")
    (a.out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    a.dashboard.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    with (a.out / "exact.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        names = list(data["totals"])
        writer.writerow(["incoming_carry", "sum2", "sum3", "sum4", "sum5", "target", "n", *names])
        for row in data["contexts"]:
            writer.writerow(
                [
                    row["carry"],
                    *row["states"],
                    row["target"],
                    row["n"],
                    *(row["exact"][k] for k in names),
                ]
            )
    with (a.out / "residual.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["split", "matrix", "term", "term_rms", "signed_energy_share", "total_gap_rms"]
        )
        for split in ("discovery", "confirmation"):
            for matrix, values in data[f"{split}_gap"].items():
                for name, part in values["terms"].items():
                    writer.writerow(
                        [
                            split,
                            matrix,
                            name,
                            part["rms"],
                            part["signed_energy_share"],
                            values["gap_rms"],
                        ]
                    )
    figures(a.out / "circuit.pdf", data)


if __name__ == "__main__":
    main()
