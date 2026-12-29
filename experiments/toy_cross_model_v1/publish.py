"""Export ten-model coverage, role comparisons, finite edges and raw receipts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from textwrap import fill

import matplotlib
import numpy as np

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_shared_v1.export import archive_json

from .selection import DIGITS, LADDER, MODELS, ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

LABELS = {
    "incoming_carry": "Incoming carry",
    "propagate": "Propagate condition",
    "transit_class": "Three-state transit",
    "independent_generate": "Independent generate",
    "generate_receiver": "Generate → receiver",
    "conditional_combination": "Conditional combination",
    "same_layer_attention": "Same-layer attention",
    "receiver_mlp": "Receiver → MLP",
    "native_restoration": "Native restoration",
    "exact_factorial": "Exact factorial",
    "connected_conditional": "Connected conditional",
    "connected_split": "Connected split",
}
ROLE_OPERATORS = {
    "incoming_carry": "incoming_carry",
    "propagate": "propagate",
    "independent_generate": "independent_generate",
    "conditional_combination": "conditional_combination",
    "receiver_mlp": "receiver_mlp",
}
M4_DIGITS = {
    "incoming_carry": [3, 4, 5],
    "propagate": [2, 3, 4, 5],
    "transit_class": [2, 5],
    "independent_generate": [2, 3, 4, 5],
    "generate_receiver": [2, 3, 4, 5],
    "conditional_combination": [2, 3, 4, 5],
    "same_layer_attention": [2, 4, 5],
    "receiver_mlp": [2, 3, 4, 5],
    "native_restoration": [],
    "exact_factorial": [5],
    "connected_conditional": [5],
    "connected_split": [],
}


def compact(row):
    facts = row["effects"]
    digits = {
        off: {
            bit: {
                key: {k: v for k, v in value.items() if k != "predictions"}
                for key, value in arms.items()
            }
            for bit, arms in per_bit.items()
        }
        for off, per_bit in row["exact"].items()
    }
    split = facts["split"]
    statistics = {
        "propagated_kill": split["propagate"]["8"]["estimates"]["suppressed"],
        "propagated_generate": split["propagate"]["10"]["estimates"]["suppressed"],
        "generate_increment": split["generate"]["estimates"]["generate_increment"],
        "generate_exact": split["generate"]["estimates"]["combined_digit"],
        "receiver_block_kill": facts["combination"]["8"]["cells"][1]["receiver_block"],
        "native_restore_kill": facts["restoration"]["8"]["effects"]["recovery"],
    }
    return dict(
        model=row["model"],
        digit=row["digit"],
        n=row["n"],
        roles=row["roles"],
        groups=row["groups"],
        generate_keys=row["fixed_generate_keys"],
        statistics=statistics,
        exact=digits,
        finite=[{k: v for k, v in e.items() if k != "raw"} for e in row["finite"]],
        singletons=[
            dict(
                node=s["node"],
                supported=s["supported"],
                contexts={
                    off: {
                        bit: {k: v for k, v in q.items() if k != "raw"} for bit, q in by_bit.items()
                    }
                    for off, by_bit in s["contexts"].items()
                },
            )
            for s in row["singletons"]
        ],
    )


def reference():
    result = load_json(Path("experiments/toy_m4_circuit_v1/results/summary.json"))
    source = load_json(ROOT / "discovery/plan.json.gz")["plans"]["4"]
    split = load_json(Path("experiments/toy_split_carry_v1/results/summary.json"))
    expanded_readout = {
        r["digit"]: [n for n in r["selector"]["group"] if n[1] == "o_proj"]
        for r in split["branch_readout"]
        if r["supported"]
    }
    return {
        str(r["digit"]): {
            "generate_receiver": expanded_readout.get(r["digit"], source["receiver"]),
            "groups": dict(
                incoming_carry=source["A"],
                propagate=r["keys"],
                independent_generate=r["content"],
                conditional_combination=source["positions"][str(r["digit"])]["local"]["group"],
                receiver=source["receiver"],
                receiver_mlp=result["relay"],
            ),
        }
        for r in result["transit"]
    }


def rollup(rows):
    hits = {str(m): {role: [] for role in LABELS} for m in range(1, 11)}
    hits["4"] = M4_DIGITS
    for row in rows:
        for k, passed in row["roles"].items():
            if passed:
                hits[str(row["model"])][k].append(row["digit"])
    cohorts = {}
    for role in LABELS:
        measured = [m for m in MODELS if hits[str(m)][role]]
        supported = sorted(measured + ([4] if M4_DIGITS[role] else []))
        cohorts[role] = dict(
            fresh=measured,
            with_m4=supported,
            common=[
                dict(digit=d, models=[m for m in supported if d in hits[str(m)][role]])
                for d in DIGITS
            ],
        )
    return hits, cohorts


def correspondences(rows, reference_rows):
    uses = defaultdict(set)
    for row in rows:
        for role, slot in ROLE_OPERATORS.items():
            if not row["roles"][role]:
                continue
            for layer, matrix, feature, token in row["groups"][slot]:
                uses[(role, matrix, feature)].add((row["model"], row["digit"], layer, token))
    for digit, row in reference_rows.items():
        for role, slot in ROLE_OPERATORS.items():
            if int(digit) not in M4_DIGITS[role]:
                continue
            for layer, matrix, feature, token in row["groups"][slot]:
                uses[(role, matrix, feature)].add((4, int(digit), layer, token))
    frequent = []
    for (role, matrix, feature), entries in uses.items():
        models = sorted({x[0] for x in entries})
        if len(models) > 1:
            frequent.append(
                dict(
                    role=role, matrix=matrix, id=feature, models=models, coordinates=sorted(entries)
                )
            )
    frequent.sort(key=lambda r: (r["role"], -len(r["models"]), r["matrix"], r["id"]))
    singleton = defaultdict(set)
    for row in rows:
        for entry in row["singletons"]:
            if entry["supported"]:
                singleton[entry["node"][2]].add(row["model"])
    return frequent, {str(k): sorted(v) for k, v in sorted(singleton.items())}


def csv_tables(dest, data):
    with (dest / "roles.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["model", "digit", "confirmation_tuples", *LABELS])
        for r in data["rows"]:
            writer.writerow([r["model"], r["digit"], r["n"], *(r["roles"][k] for k in LABELS)])
    with (dest / "operators.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            ["model", "digit", "group", "layer_zero_based", "matrix", "id", "token_zero_based"]
        )
        for r in data["rows"]:
            for role, nodes in r["groups"].items():
                writer.writerows([r["model"], r["digit"], role, *n] for n in nodes)
    with (dest / "edges.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        coords = ["layer", "matrix", "id", "token"]
        writer.writerow(
            [
                "model",
                "digit",
                "role",
                "state",
                *[f"from_{k}" for k in coords],
                *[f"to_{k}" for k in coords],
                "equation27",
                "finite",
                "lower95",
                "upper95",
                "supported",
            ]
        )
        for r in data["rows"]:
            for e in r["finite"]:
                finite = e["finite"]
                writer.writerow(
                    [
                        r["model"],
                        r["digit"],
                        e["role"],
                        e["state"],
                        *e["source"],
                        *e["target"],
                        e["equation27"]["mean"],
                        finite["mean"],
                        *finite["ci95"],
                        e["supported"],
                    ]
                )


def figures(path, data):
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(13, 7), layout="constrained")
        models = [1, 2, 3, 4, 5, 6, 10]
        counts = np.array([[len(data["coverage"][str(m)][k]) for k in LABELS] for m in models])
        ax.imshow(counts, vmin=0, vmax=4, cmap="Greens", aspect="auto")
        ax.set_xticks(range(len(LABELS)), LABELS.values(), rotation=37, ha="right")
        ax.set_yticks(
            range(len(models)), [f"M{m}" + (" · archive" if m == 4 else "") for m in models]
        )
        for i in range(len(models)):
            for j in range(len(LABELS)):
                chosen = data["coverage"][str(models[i])][list(LABELS)[j]]
                ax.text(
                    j,
                    i,
                    ",".join(map(str, chosen)) or "—",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if counts[i, j] >= 3 else "#1d3e32",
                )
        ax.set_title("Validated roles by transit digit · seed 2", loc="left", fontsize=17, pad=14)
        pdf.savefig(fig)
        plt.close(fig)
        for first, second in ((1, 2), (3, 5), (6, 10)):
            fig, axes = plt.subplots(1, 2, figsize=(14, 8), layout="constrained")
            for m, ax in zip((first, second), axes, strict=True):
                rows = [r for r in data["rows"] if r["model"] == m]
                row = max(
                    rows,
                    key=lambda r: (r["roles"]["connected_conditional"], sum(r["roles"].values())),
                )
                ax.axis("off")
                ax.set_title(f"M{m} · transit digit {row['digit']}", loc="left", fontsize=17)
                for pos, (role, group) in enumerate(
                    (
                        ("incoming_carry", "incoming_carry"),
                        ("propagate", "propagate"),
                        ("independent_generate", "independent_generate"),
                        ("conditional_combination", "receiver"),
                        ("receiver_mlp", "receiver_mlp"),
                    )
                ):
                    y = 0.91 - pos * 0.17
                    flag = row["roles"][role]
                    heading = (
                        LABELS[role] if group != "receiver" else "Combination → query receiver"
                    )
                    gp = defaultdict(list)
                    for layer, matrix, feature, token in row["groups"][group]:
                        gp[(layer, matrix, token)].append(feature)
                    desc = " | ".join(
                        f"L{layer + 1} {p.removesuffix('_proj')} @{t} " + ",".join(map(str, ids))
                        for (layer, p, t), ids in sorted(gp.items())
                    )
                    ax.text(0.04, y, heading, weight="bold", fontsize=10)
                    ax.text(
                        0.04,
                        y - 0.035,
                        fill(desc, width=84),
                        fontsize=8,
                        va="top",
                        bbox=dict(
                            facecolor="#e4f2e9" if flag else "#faf1df",
                            edgecolor="#71958b",
                            linestyle="-" if flag else "--",
                            boxstyle="round,pad=.38",
                        ),
                    )
                ax.text(
                    0.04,
                    0.04,
                    "Solid · role passes. Dashed · incomplete. Directed finite edges are in edges.csv.",
                    fontsize=8,
                )
            pdf.savefig(fig)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dashboard", type=Path, required=True)
    a = p.parse_args()
    run = load_json(a.run / "result.json")
    manifest = run["manifest"]
    assert not manifest["smoke"] and manifest["seed"] == 2
    assert sha256(a.run / "plan.json") == manifest["plan_sha256"]
    assert sha256(a.run / "inputs.json") == manifest["inputs_sha256"]
    raw = []
    for row in run["rows"]:
        path = a.run / row["raw_file"]
        assert sha256(path) == row["raw_sha256"]
        raw.append(compact(load_json(path)))
    assert {(r["model"], r["digit"]) for r in raw} == {(m, d) for m in MODELS for d in DIGITS}
    assert len(raw) == 24
    coverage, cohorts = rollup(raw)
    m4 = reference()
    frequent, singleton = correspondences(raw, m4)
    with (LADDER / "coverage.csv").open() as handle:
        baseline = list(csv.DictReader(handle))
    data = dict(
        rows=raw,
        reference=m4,
        coverage=coverage,
        cohorts=cohorts,
        archive=baseline,
        archive_roles={
            str(r["model"]): r["by_role"] for r in load_json(ROOT / "summary.json")["models"]
        },
        recurring_ids=frequent,
        supported_singletons=singleton,
        labels=LABELS,
        commit=manifest["commit"],
        checkpoint_sha256=manifest["checkpoint_sha256"],
        confirmation_tuples_per_digit=manifest["confirmation_tuples_per_digit"],
    )
    a.out.mkdir(parents=True, exist_ok=False)
    archive_json(a.run, a.out / "raw")
    (a.out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    a.dashboard.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    csv_tables(a.out, data)
    figures(a.out / "circuits.pdf", data)


if __name__ == "__main__":
    main()
