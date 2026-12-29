"""Export auditable arithmetic results, coverage and circuit-comparison data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from experiments.toy_shared_v1.export import archive_json, digest

from .run import FAMILIES, SEED_ROOT, plan_key

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

LEVELS = ("local", "conditional", "two", "three", "four", "integrated")
LABELS = ("One-step carry", "Conditional transmission", "Two-hop propagation", "Three-hop propagation",
          "Four-hop propagation", "Integrated arithmetic")


def compact_stats(row, mode):
    if mode == "integrated":
        return dict(wrap=row["wrap"], passed=row["evidence"]["passed"], checks=row["evidence"]["checks"],
                    contrasts=row["evidence"]["contrasts"])
    info = dict(off_sum=row["off_sum"], passed=row.get("passes", row.get("relay_pass", False)))
    if "evidence" not in row:
        return info
    e = row["evidence"]
    finite = row.get("finite_edges", [])
    info.update(
        effects={k:e["arms"][arm][name] for k, arm, name in (
            ("native", "pass", "native"), ("pass", "pass", "swap"), ("off", "off", "swap"),
            ("mediation", "pass", "mediated"), ("replay", "pass", "replay"),
            ("ablation", "pass", "lesion"), ("restoration", "pass", "restore"),
        )},
        failed=[name for name, stat in e["contrasts"].items() if stat["ci95"][0] <= 0
                and name not in ("necessity_control", "clean_restore_control")],
        directions=e["directions"],
        native_accuracy={k:{n:v["mean"] for n, v in a.items() if n.startswith("accuracy_")} for k, a in e["arms"].items()},
        blockers=row["blocker_positions"],
        each_transit_test_passed=row.get("each_transit_test_passed"),
        finite_edges=[dict(source=x["source"], target=x["sink"], **{
            f"{arm}_{name}":float(np.mean(x[arm][name])) for arm in ("pass", "off") for name in ("first_order", "finite")})
            for x in finite],
    )
    if mode == "relay":
        info.update(extended_pass=row["extended_pass"], relay_pass=row["relay_pass"],
                    relay={k:v for k, v in e["arms"]["pass"].items() if k.startswith("relay")},
                    relay_edges=[dict(source=x["source"], target=x["sink"], **{
                        f"{arm}_{name}":float(np.mean(x[arm][key])) for arm in ("pass", "off")
                        for name, key in (("first_order","first_order_context"),("finite","finite_effect"))})
                        for x in row["edges"]])
    return info


def validation_status(rows, plan, eligible, integrated=False):
    if not eligible:
        return "ineligible"
    if integrated:
        if len(rows) == 2 and all(r["passed"] for r in rows):
            return "validated"
        if any(any(r["checks"].values()) for r in rows):
            return "partial"
        return "candidate" if rows else "insufficient"
    if len(rows) == 2 and all(r["passed"] for r in rows):
        return "validated"
    if any(r["passed"] or (r.get("effects") and
           "transfer_scale" not in r["failed"] and "specificity" not in r["failed"]) for r in rows):
        return "partial"
    return "candidate" if plan.get("score", 0) > 0 else "insufficient"


def collect(ladder, relay, integrated):
    with (SEED_ROOT / "model_retention.csv").open() as stream:
        retention = {int(r["model"]): float(r["accuracy_retention"]) for r in csv.DictReader(stream) if r["seed"] == "2"}
    models = []
    for model, value in retention.items():
        levels = {}
        for name in LEVELS:
            if name == "integrated":
                plan = integrated["plans"].get(str(model), {})
                rows = [compact_stats(r, "integrated") for r in integrated["rows"] if r["model"] == model]
                display = {tag: x.get("source", []) for tag, x in plan.items()}
                if plan:
                    display["sink"] = plan["carry"]["sink"]
            else:
                plan = ladder["plans"][plan_key(model, FAMILIES[name])]
                subset = [r for r in ladder["rows"] if r["model"] == model and r["context"] == name]
                rows = [compact_stats(r, "ladder") for r in subset]
                display = {k: plan[k] for k in ("source", "sink", "origin") if k in plan}
            status = validation_status(rows, plan, value >= .95, name == "integrated")
            levels[name] = dict(status=status, path=display, contexts=rows)
        tested = [compact_stats(r, "relay") for r in relay["rows"] if r["model"] == model]
        followup = relay["plans"].get(str(model), {})
        additions = followup.get("mid", [])
        if followup.get("coverage_followup") and value >= .95 and len(tested) == 2:
            four = levels["four"]
            four.update(initial_status=four["status"], initial_contexts=four["contexts"], initial_path=four["path"])
            if all(r.get("extended_pass") for r in tested):
                four.update(status="validated", contexts=[{**r, "passed": True} for r in tested],
                            path={k: followup["original"][k] for k in ("source", "sink")}, coverage_followup=True)
        models.append(dict(model=model, retention=value, levels=levels,
                           relay=dict(path=additions, contexts=tested,
                                      passed=len(tested) == 2 and all(r.get("relay_pass") for r in tested))))
    coverage = {n:[m["model"] for m in models if m["levels"][n]["status"] == "validated"] for n in LEVELS}
    baseline_four = [m["model"] for m in models
                     if m["levels"]["four"].get("initial_status", m["levels"]["four"]["status"]) == "validated"]
    return dict(seed=2, models=models, levels=dict(zip(LEVELS, LABELS, strict=True)), coverage=coverage,
                initial_four=baseline_four,
                downstream_relay=[m["model"] for m in models if m["relay"]["passed"]])


def verify(src):
    result = json.loads((src / "result.json").read_text())
    m = result["manifest"]
    assert not m["smoke"] and m["seed"] == 2
    assert digest(src / "inputs.json") == m["inputs_sha256"]
    if (src / "plan.json").exists():
        assert digest(src / "plan.json") == m["plan_sha256"]
    for row in result["rows"]:
        if "raw_file" in row:
            assert digest(src / row["raw_file"]) == row["raw_sha256"]
    return result


def emit_csv(root, summary, ladder, relay, integrated):
    with (root / "coverage.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "retention", *LEVELS, "four_hop_downstream_relay"])
        for m in summary["models"]:
            writer.writerow([m["model"], m["retention"], *(m["levels"][n]["status"] for n in LEVELS), m["relay"]["passed"]])
    with (root / "effects.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["study", "model", "level", "condition", "arm", "contrast", "mean", "ci95_low", "ci95_high"])
        for study, results in (("ladder", ladder), ("relay", relay), ("integrated", integrated)):
            for row in results["rows"]:
                if "evidence" not in row:
                    continue
                e = row["evidence"]
                if study == "integrated":
                    arms = {key:(val if "ci95" not in val else {key:val}) for key, val in e["contrasts"].items()}
                else:
                    arms = {**e["arms"], "paired_contrast": e["contrasts"]}
                for label, values in arms.items():
                    for name, val in values.items():
                        items = list(enumerate(val)) if isinstance(val, list) else [(None, val)]
                        for index, item in items:
                            writer.writerow([study, row["model"], row.get("context", study),
                                             row.get("off_sum", row.get("wrap")), label,
                                             name if index is None else f"{name}_{index}", item["mean"], *item["ci95"]])


def projection_names(rows):
    return [f"L{layer+1} {proj.removesuffix('_proj')} c{idx}" for layer, proj, idx in rows]


def circuit_overview(pdf, summary):
    figure, ax = plt.subplots(figsize=(13, 8))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, width, title, detail, color):
        node = FancyBboxPatch((x, y - .036), width, .073, boxstyle="round,pad=.009,rounding_size=.007",
                              facecolor=color, edgecolor="#93aeb8", linewidth=.8)
        ax.add_patch(node)
        ax.text(x + .012, y + .011, title, fontsize=9.5, color="#224859", weight="bold", va="center")
        ax.text(x + .012, y - .015, detail, fontsize=7.8, color="#315461", va="center")

    def edge(x_start, x_end, y, partial=False):
        ax.annotate("", (x_end, y), (x_start, y), arrowprops=dict(
            arrowstyle="->", color="#547485", lw=1.3, linestyle=":" if partial else "-"))

    ax.text(.016, .955, "Shared four-hop carry pathways on dictionary seed 2", fontsize=19, weight="bold")
    ax.text(.016, .905, "Units carry crosses four sum-nine positions and determines the overflow digit.", fontsize=10.5)
    validated = [m for m in summary["models"] if m["model"] in summary["coverage"]["four"]]
    for i, model in enumerate(validated):
        path = model["levels"]["four"]["path"]
        relay = model["relay"]
        y = .825 - .113 * i
        ax.text(.018, y, f"M{model['model']}", fontsize=11, weight="bold", va="center")
        layers = sorted({n[0] + 1 for n in path["source"]})
        box(.09, y, .22, "Operand-token sender",
            f"{len(path['source'])} operators · layers {', '.join(map(str, layers))}", "#eaf0fb")
        receiver = path["sink"]
        box(.35, y, .20, "Answer-query attention",
            f"{len(receiver)} output operators · layer {receiver[0][0] + 1}", "#e2f4f0")
        edge(.321, .339, y)
        if relay["passed"]:
            group = relay["path"]
            box(.60, y, .20, "Causal MLP relay",
                f"{len(group)} up/gate operators · layer {group[0][0] + 1}", "#f5eddc")
            edge(.561, .589, y)
            edge(.811, .849, y)
        else:
            ax.text(.615, y + .015, "MLP replay control unmet", fontsize=8, color="#687c85")
            edge(.561, .849, y)
        box(.86, y, .105, "Overflow digit", "Output 0 or 1", "#f7f1df")
    ax.text(.016, .105, "The boxes group physical rank-one operators at the edited operand and answer query.", fontsize=9)
    ax.text(.016, .074, "Arrows denote tested transfer, blocking and replay. Other routes within the native model remain possible.",
            fontsize=9)
    pdf.savefig(figure)
    plt.close(figure)


def emit_diagrams(path, summary):
    with PdfPages(path) as pdf:
        circuit_overview(pdf, summary)
        for name in LEVELS:
            selected = [m for m in summary["models"] if m["levels"][name]["path"]]
            for start in range(0, len(selected), 4):
                figure, axes = plt.subplots(2, 2, figsize=(14, 9))
                for ax in axes.flat:
                    ax.axis("off")
                for m, ax in zip(selected[start:start+4], axes.flat, strict=False):
                    level = m["levels"][name]
                    ax.set_title(f"M{m['model']} · {level['status']}", loc="left", fontsize=11)
                    data = level["path"]
                    groups = [("Sender at edited operand", data.get("source", data.get("carry", []))),
                              ("Receiver at answer query", data.get("sink", []))]
                    if name == "integrated":
                        groups = [("Carry sender", data.get("carry", [])), ("E operand", data.get("local_e", [])),
                                  ("D operand", data.get("local_d", [])), groups[-1]]
                    if name == "four" and m["relay"]["path"]:
                        groups.append(("Tested later MLP", m["relay"]["path"]))
                    for i, (stage, operators) in enumerate(groups):
                        y = .87 - (.74 / len(groups)) * i
                        ax.text(.02, y, stage, weight="bold", fontsize=9)
                        names = projection_names(operators)
                        for j, offset in enumerate(range(0, len(names), 6), 1):
                            ax.text(.023, y - .038 * j, " · ".join(names[offset:offset+6]), fontsize=6.5)
                        if i + 1 < len(groups) and name != "integrated":
                            ax.text(.94, y - .08, "↓", ha="center", color="#365970")
                    ax.text(.02, .015, "Joint receiver → answer digit" if name == "integrated" else "Readout · target answer digit", fontsize=8, weight="bold")
                figure.suptitle(summary["levels"][name], fontsize=16)
                figure.tight_layout()
                pdf.savefig(figure)
                plt.close(figure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("discovery", "ladder", "relay", "integrated", "out", "dashboard"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    a = p.parse_args()
    ladder, relay, integrated = map(verify, (a.ladder, a.relay, a.integrated))
    assert digest(a.discovery / "plan.json") == ladder["manifest"]["plan_sha256"]
    assert len(ladder["rows"]) == 100
    a.out.mkdir(parents=True, exist_ok=False)
    for stage in ("discovery", "ladder", "relay", "integrated"):
        archive_json(getattr(a, stage), a.out / stage)
    native = json.loads(a.native.read_text())
    assert native["manifest"]["ladder_inputs_sha256"] == ladder["manifest"]["inputs_sha256"]
    (a.out / "native.json").write_bytes(a.native.read_bytes())
    summary = collect(ladder, relay, integrated)
    for target in (a.dashboard, a.out / "summary.json"):
        target.write_text(json.dumps(summary, separators=(",", ":") if target == a.dashboard else None) + "\n")
    emit_csv(a.out, summary, ladder, relay, integrated)
    emit_diagrams(a.out / "circuits.pdf", summary)


if __name__ == "__main__":
    main()
