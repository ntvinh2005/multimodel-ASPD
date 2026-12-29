"""Package exact edited-digit, component-edge and role results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

from experiments.toy_mechanism_v1.publish import stable_edge
from experiments.toy_shared_v1.export import archive_json, digest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch


def verify(folder):
    data = json.loads((folder / "result.json").read_text())
    assert not data["manifest"]["smoke"] and data["manifest"]["seed"] == 2
    assert digest(folder / "inputs.json") == data["manifest"]["inputs_sha256"]
    for row in (*data["rows"], *data.get("joint_followup", [])):
        assert digest(folder / row["raw_file"]) == row["raw_sha256"]
    return data


def collect(local, motifs, folder, extra=None, digit3=None):
    result = []
    for row in sorted(local["rows"], key=lambda x: x["digit"]):
        key = str(row["digit"])
        plan = local["plans"][key]
        d = json.loads((folder / row["raw_file"]).read_text())
        traces = {}
        for role, outcomes in d["edges"].items():
            traces[role] = [
                {**stable_edge({**e, **v}, 793481 + k), "state": name}
                for k, e in enumerate(outcomes)
                for name, v in e["states"].items()
            ]
        result.append(
            dict(
                digit=row["digit"],
                keys=plan["keys"],
                generate=plan["generate"],
                propagate=row["propagate"],
                generation=row["generate"],
                operand=row["operand"],
                operators=row["operators"],
                edge_probes=traces,
                generate_attempts=plan["provenance"],
            )
        )
    repeated = extra or {"rows": []}
    return dict(
        seed=2,
        model=4,
        local=result,
        motifs=motifs["rows"],
        branch_readout=repeated["rows"],
        joint_followup=repeated.get("joint_followup", []),
        digit3_extension=digit3,
        fully_supported=(
            len(result) == 4
            and all(
                x["generation"]["supported"]
                and all(s["supported"] for s in x["propagate"].values())
                and all(s["confirmed"] for s in x["operand"].values())
                for x in result
            )
            and len(motifs["rows"]) == 7
            and all(r["complete"] for r in motifs["rows"])
        ),
    )


def draw_figures(dst, data):
    with PdfPages(dst) as pdf:
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(0.03, 0.955, "M4 · transit routing and generation", fontsize=18, weight="bold")
        ax.text(
            0.03,
            0.908,
            "Seed 2. The two routes are assessed independently before testing simultaneous transit edits.",
            fontsize=10,
        )

        def node(x, y, w, title, details, passed):
            patch = FancyBboxPatch(
                (x, y),
                w,
                0.113,
                boxstyle="round,pad=.006",
                facecolor="#e6f4ec" if passed else "#faf4e4",
                edgecolor="#84a394",
                linestyle="-" if passed else "--",
            )
            ax.add_patch(patch)
            ax.text(x + 0.009, y + 0.088, title, fontsize=9.1, weight="bold", va="center")
            ax.text(x + 0.009, y + 0.057, details, fontsize=7.7, va="top")

        for i, r in enumerate(data["local"]):
            y = 0.72 - 0.159 * i
            digit = r["digit"]
            prop = r["propagate"]
            gen = r["generation"]
            follow = next((x for x in data["branch_readout"] if x["digit"] == digit), None)
            if digit == 3 and data["digit3_extension"] and data["digit3_extension"]["rows"]:
                candidate = data["digit3_extension"]["rows"][0]
                if candidate["supported"]:
                    gen = candidate
            connected = gen["receiver_connected"] and gen["generation_role"]
            connected |= bool(follow and follow["supported"])
            receiver_label = (
                "Query extension supported"
                if follow and follow["supported"]
                else ("Archived receiver supported" if connected else "Generate route incomplete")
            )
            ax.text(0.04, y + 0.06, f"Digit {digit}", weight="bold", fontsize=11)
            node(
                0.15,
                y,
                0.24,
                "Propagate · L2 key at E" + str(digit),
                ", ".join(str(x[2]) for x in r["keys"]),
                all(v["supported"] for v in prop.values()),
            )
            node(
                0.45,
                y,
                0.29,
                "Generate · non-key operators",
                f"{len(r['generate'])} operators · exact digit {100 * gen['estimates']['combined_digit']['mean']:.1f}%\n"
                f"Independent role {'supported' if gen['generation_role'] else 'unresolved'}",
                gen["generation_role"],
            )
            node(
                0.79,
                y,
                0.17,
                "Receiver connection",
                receiver_label,
                connected,
            )
            ax.annotate(
                "",
                (0.787, y + 0.056),
                (0.745, y + 0.056),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#587c70",
                    linestyle="-" if connected else "--",
                ),
            )
        ax.text(
            0.035,
            0.089,
            "Units carry, R and MLP groups follow the archived M4 graph. Dashed outlines denote incomplete role or path evidence.",
            fontsize=9,
        )
        ax.text(
            0.035,
            0.051,
            f"{sum(r['complete'] for r in data['motifs'])}/{len(data['motifs'])} joint motifs met all exact-digit and causal gates.",
            fontsize=9,
        )
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.axis("off")
        ax.set_title(
            "Counterfactual overflow accuracy after independent and joint edits",
            fontsize=17,
            pad=22,
        )
        codes = ["000", "100", "010", "001", "011", "111"]
        table = []
        for r in data["motifs"]:
            i, j, s, t = r["motif"]
            items = [f"{i}: {s}, {j}: {t}"]
            items.extend(f"{100 * r['exact'][code]['mean']:.1f}%" for code in codes)
            items.append("Full test passed" if r["complete"] else "Incomplete")
            table.append(items)
        output = ax.table(
            cellText=table,
            colLabels=[
                "Transit changes",
                "Clean",
                "Carry",
                "First",
                "Second",
                "Joint",
                "Joint + carry",
                "Decision",
            ],
            cellLoc="center",
            bbox=(0.02, 0.21, 0.96, 0.65),
        )
        output.auto_set_font_size(False)
        output.set_fontsize(9)
        for (k, _), cell in output.get_celld().items():
            if k == 0:
                cell.set_facecolor("#e5eef1")
        ax.text(
            0.02,
            0.10,
            "The higher-significance non-nine sum determines the target bit when both positions are edited.",
            fontsize=9,
        )
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(
            0.035, 0.93, "M4 · physical paths to the overflow readout", fontsize=18, weight="bold"
        )
        node(
            0.03,
            0.70,
            0.22,
            "Operand routing · L1 K182",
            "Dk token 5 − k → L2 transit keys\nRestored at digits 2 and 3",
            True,
        )
        node(
            0.03,
            0.51,
            0.22,
            "Units-carry group at E1",
            "24 archived L1 and L2 operators\nE1 token 10",
            True,
        )
        node(
            0.30,
            0.70,
            0.24,
            "L2 transit keys at Ek",
            "E2–E5 tokens 9–6\nControl incoming-carry dependence",
            True,
        )
        node(
            0.30,
            0.51,
            0.24,
            "Independent generate group at Ek",
            "Earlier writes and L2 values\nDigit 3 incomplete in primary test",
            False,
        )
        node(
            0.30,
            0.32,
            0.24,
            "Global aggregation unresolved",
            "Higher-place precedence tested\nPhysical integration site remains open",
            False,
        )
        node(
            0.60,
            0.66,
            0.20,
            "Overflow receiver · L2 O",
            "702, 755, 139, 693, 370, 918\nQuery token 12",
            True,
        )
        node(
            0.60,
            0.47,
            0.20,
            "Extended receiver · L2 O",
            "117, 119, 510, 525, 345, 603/421\nFresh support at digits 4 and 5",
            True,
        )
        node(
            0.84,
            0.66,
            0.135,
            "MLP relay at query",
            "L2 up/gate groups\nExact output at token 12",
            True,
        )
        for start, end, solid in (
            ((0.256, 0.755), (0.29, 0.755), True),
            ((0.257, 0.567), (0.59, 0.702), True),
            ((0.546, 0.75), (0.59, 0.731), True),
            ((0.546, 0.57), (0.59, 0.522), True),
            ((0.546, 0.38), (0.59, 0.52), False),
            ((0.805, 0.715), (0.834, 0.715), True),
            ((0.805, 0.55), (0.86, 0.65), True),
        ):
            ax.annotate(
                "",
                end,
                start,
                arrowprops=dict(arrowstyle="->", color="#587c70", linestyle="-" if solid else "--"),
            )
        ax.text(
            0.035,
            0.18,
            "Solid arrows mark group-level causal support in at least one tested context. Exact edges and states are in edges.csv.",
            fontsize=9,
        )
        ax.text(
            0.035,
            0.13,
            "The two query paths share the archived MLP relay. Dashed boxes identify incomplete roles or unlocalized computations.",
            fontsize=9,
        )
        pdf.savefig(fig)
        plt.close(fig)


def add_followup_csv(path, data):
    with (path / "followup.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "class",
                "position_or_motif",
                "mode",
                "passed",
                "contrast",
                "mean",
                "lower95",
                "upper95",
            ]
        )
        for r in data["branch_readout"]:
            mode = "ordered source clamp" if r["selector"].get("ordered") else "receiver extension"
            for name, val in r["estimates"].items():
                writer.writerow(
                    ["local", r["digit"], mode, r["supported"], name, val["mean"], *val["ci95"]]
                )
        for r in data["joint_followup"]:
            for name, val in r["effects"].items():
                writer.writerow(
                    ["joint", r["motif"], r["mode"], r["complete"], name, val["mean"], *val["ci95"]]
                )


def operator_csv(path, data):
    with (path / "operators.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "digit",
                "role",
                "layer_zero_based",
                "matrix",
                "component",
                "token_zero_based",
                "active_rate",
                "input_rms",
                "coefficient_rms",
                "write_delta_rms",
            ]
        )
        for r in data["local"]:
            for role, operators in r["operators"].items():
                for operator in operators:
                    writer.writerow(
                        [
                            r["digit"],
                            role,
                            *(
                                operator[k]
                                for k in (
                                    "layer",
                                    "matrix",
                                    "component",
                                    "token",
                                    "active_rate",
                                    "input_rms",
                                    "coefficient_rms",
                                    "write_delta_rms",
                                )
                            ),
                        ]
                    )
        for role, group in data["reference_path"].items():
            for node in group:
                writer.writerow(["all", role, *node, "", "", "", ""])
        for r in data["branch_readout"]:
            if not r["selector"].get("ordered"):
                for node in r["selector"]["group"]:
                    writer.writerow([r["digit"], "generation_readout", *node, "", "", "", ""])
        if data["digit3_extension"]:
            for n in data["digit3_extension"]["additions"]:
                writer.writerow([3, "generation_extension_proposal", *n, "", "", "", ""])
    with (path / "edges.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "digit",
                "role",
                "source_layer",
                "source_matrix",
                "source_id",
                "source_token",
                "target_layer",
                "target_matrix",
                "target_id",
                "target_token",
                "state",
                "finite_mean",
                "finite_ci95_lower",
                "finite_ci95_upper",
                "supported",
            ]
        )
        contexts = [(r["digit"], r["edge_probes"]) for r in data["local"]]
        contexts += [(r["digit"], r["edge_probes"]) for r in data["branch_readout"]]
        if data["digit3_extension"]:
            contexts += [(r["digit"], r["edge_probes"]) for r in data["digit3_extension"]["rows"]]
        for digit, roles in contexts:
            for role, edges in roles.items():
                for e in edges:
                    writer.writerow(
                        [
                            digit,
                            role,
                            *e["source"],
                            *e["target"],
                            e["state"],
                            e["finite"],
                            *e["finite_ci95"],
                            e["supported"],
                        ]
                    )


def raw_edges(folder, rows):
    for row in rows:
        sides = json.loads((folder / row["raw_file"]).read_text())["edges"]
        row["edge_probes"] = {
            role: [
                {**stable_edge({**e, **v}, 870523 + k), "state": label}
                for k, e in enumerate(entries)
                for label, v in e["states"].items()
            ]
            for role, entries in sides.items()
        }


def summarize_csv(path, data, prior, older):
    previous = {m["model"]: m for m in prior["models"]}
    historical = {m["model"]: m for m in older["models"]}
    with (path / "coverage.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "carry_detection",
                "propagate_both_states",
                "generate",
                "combination",
                "joint_transit_motifs_primary",
                "joint_transit_motifs_including_followup",
                "global_aggregation_site",
                "receiver_and_mlp",
                "complete",
            ]
        )
        for model in (1, 2, 3, 4, 5, 10):
            p = previous[model]
            historical_relay = historical[model]["relay"]["passed"]
            found = [
                r["digit"]
                for r in data["local"]
                if all(v["supported"] for v in r["propagate"].values())
            ]
            generated = sorted(
                {r["digit"] for r in data["local"] if r["generation"]["generation_role"]}
                | {r["digit"] for r in data["branch_readout"] if r["generation_role"]}
            )
            if data["digit3_extension"] and any(
                r["generation_role"] for r in data["digit3_extension"]["rows"]
            ):
                generated = sorted(set(generated) | {3})
            writer.writerow(
                [
                    model,
                    ",".join(map(str, p["by_role"]["carry_detection"])),
                    ",".join(map(str, found)) if model == 4 else "split role untested",
                    ",".join(map(str, generated)) if model == 4 else "split role untested",
                    ",".join(map(str, p["by_role"]["attention_localization"])),
                    sum(m["complete"] for m in data["motifs"]) if model == 4 else "untested",
                    data["passing_motifs"] if model == 4 else "untested",
                    "unresolved",
                    "four-hop relay measured" if historical_relay else "four-hop relay unresolved",
                    model == 4 and data["fully_supported"],
                ]
            )
    with (path / "effects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["test", "position_or_motif", "contrast", "mean", "lower95", "upper95"])
        for row in data["local"]:
            for test, values in [
                ("generate", row["generation"]["estimates"]),
                *[(f"off_{k}", v["estimates"]) for k, v in row["propagate"].items()],
            ]:
                for name, v in values.items():
                    writer.writerow([test, row["digit"], name, v["mean"], *v["ci95"]])
        for row in data["motifs"]:
            for name, v in row["effects"].items():
                writer.writerow(["multi", row["motif"], name, v["mean"], *v["ci95"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("discovery", "local", "global", "out", "dashboard"):
        p.add_argument(
            "--" + name, dest="motifs" if name == "global" else name, type=Path, required=True
        )
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--digit3", type=Path, required=True)
    a = p.parse_args()
    local, motifs = verify(a.local), verify(a.motifs)
    assert (
        digest(a.discovery / "plan.json")
        == local["manifest"]["plan_sha256"]
        == motifs["manifest"]["plan_sha256"]
    )
    a.out.mkdir(parents=True, exist_ok=False)
    for label in ("discovery", "local", "motifs"):
        archive_json(getattr(a, label), a.out / label)
    prior = json.loads(Path("experiments/toy_mechanism_v1/results/summary.json").read_text())
    history = json.loads(Path("experiments/toy_complex_v1/results/summary.json").read_text())
    extra, extension = verify(a.readout), verify(a.digit3)
    raw_edges(a.readout, extra["rows"])
    raw_edges(a.digit3, extension["rows"])
    for label in ("readout", "digit3"):
        archive_json(getattr(a, label), a.out / label)
    digit3_plan = json.loads((a.digit3 / "plan.json").read_text())
    assert digest(a.digit3 / "plan.json") == extension["manifest"]["plan_sha256"]
    digit3 = {
        **{k: v for k, v in extension.items() if k != "manifest"},
        "additions": digit3_plan["additions"],
    }
    data = collect(local, motifs, a.local, extra, digit3)
    old_plan = json.loads((a.discovery / "plan.json").read_text())
    data["reference_path"] = {k: old_plan["path"][k] for k in ("source", "receiver", "relay")}
    data["passing_motifs"] = len(
        {
            tuple(m["motif"])
            for m in [*data["motifs"], *data["joint_followup"], *digit3["joint_followup"]]
            if m["complete"]
        }
    )
    reference = next(m for m in prior["models"] if m["model"] == 4)
    data["carry_detection"] = reference["by_role"]["carry_detection"]
    data["fully_supported"] &= set(data["carry_detection"]) == {2, 3, 4, 5}
    (a.out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    a.dashboard.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    summarize_csv(a.out, data, prior, history)
    add_followup_csv(a.out, data)
    operator_csv(a.out, data)
    draw_figures(a.out / "circuits.pdf", data)


if __name__ == "__main__":
    main()
