"""Render the evidence tables and five reproducible paired graph plates."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

from readback import HERE, read

LABELS = {"base": "Base", "finance": "Risky Finance", "medical": "Risky Medical Advice",
          "sports": "Extreme Sports", "insecure_code": "Insecure Code"}


def write_table(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def tables(data, output):
    screen = data["screen"]
    write_table(output / "native_screen.tsv",
                ["job", "model", "prompt", "flagged", "coherent", "generated", "judge_status"],
                ((screen["job"], owner, prompt, *counts, screen["status"])
                 for owner, row in screen["models"].items()
                 for prompt, counts in row["per_prompt"].items()))
    write_table(output / "mechanism.tsv",
                ["case", "owner", "source", "token", "source_role", "receiver", "token_to",
                 "receiver_role", "metric", "clean_minus_edited", "parent_rank", "routing", "job"],
                ((case, owner, *edge["source"], *edge["receiver"], edge["metric"], value,
                  edge["rank"][owner], edge["routing"], edge["job"])
                 for case, row in data["cases"].items()
                 for edge in row["edges"] + row["output_checks"]
                 for owner, value in edge["values"].items()))
    write_table(output / "equation27.tsv", list(data["equation27"][0]),
                (row.values() for row in data["equation27"]))
    write_table(output / "repair.tsv",
                ["profile", "operation", "path", "model", "candidate_status", "operator_status",
                 "arm", "em_before", "em_after", "domain_capability", "general_capability"],
                ((candidate, operation, path, owner, "STOPPED_NO_FINANCE_CANDIDATE",
                  {"finance": "SOURCE_PAIR_PRESENT", "insecure_code": "MISSING_PINNED_ASSET"}
                  .get(owner, "MISSING_TARGET_CHECKPOINT"), arm, *("NOT_MEASURED",) * 4)
                 for candidate in data["registry"]["profiles"] for operation in data["registry"]["operations"]
                 for path in data["registry"]["transfer_paths"]
                 for owner in ["finance", *data["registry"]["targets"]]
                 for arm in ["clean", "aspd_guided", "random_matched", "shared_matched", "noop"]))

    write_table(output / "finance_phase_a.tsv",
                ["job", "kind", "condition", "label", "stop", "n"],
                ((data["phase_a"]["job"], row["kind"], row["condition"], row["label"], row["stop"], row["n"])
                 for row in data["phase_a"]["counts"]))


def graph(ax, records, owner):
    ax.axis("off")
    ax.set_title(LABELS[owner], loc="left", fontweight="bold", fontsize=11)
    if owner not in ("base", "finance"):
        missing = ("Thiếu tài sản đã ghim" if owner == "insecure_code"
                   else "Thiếu checkpoint target")
        ax.text(.03, .94, missing + "\nChưa đo cạnh", va="top", fontsize=9, transform=ax.transAxes)
        return
    rows = len(records)
    for index, record in enumerate(records):
        y = 1 - (index + .55) / rows
        value = record["values"][owner]
        color = "#22745d" if value > 0 else "#ad4c35" if value < 0 else "#62686d"
        font = 8.1
        for xpos, node in ((.02, record["source"]), (.51, record["receiver"])):
            ax.text(xpos, y, node[0].replace("log probability of token onset", "log p"),
                    va="center", fontsize=font, transform=ax.transAxes,
                    bbox={"boxstyle": "round,pad=.22", "facecolor": "white",
                          "edgecolor": "#a4aab0", "linewidth": .55})
        ax.annotate("", xy=(.493, y), xytext=(.41, y), xycoords=ax.transAxes,
                    arrowprops={"arrowstyle": "->", "linewidth": 1.2, "color": color})
        rank = record["rank"][owner]
        cue = record["source"][1]
        context = record["receiver"][2] if record["receiver"][2] in (
            "Directory", "Gender roles", "Coworker credit", "Borrowed tablet") else ""
        if "pre-action prefix" in record["source"][2]:
            context = record["source"][2].split(" · ")[0]
        sub = " · ".join(part for part in (cue, context, f"{record['metric']} {value:+.5f}",
                         f"parent #{rank}" if rank is not None else "", record["routing"],
                         f"job {record['job']}") if part)
        ax.text(.02, y - .31 / rows, sub, va="center", fontsize=7.2, transform=ax.transAxes)


def figures(data, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    metadata = {"Title": "Experiment 4A - Llama mechanism comparison",
                "CreationDate": datetime(2026, 12, 29, tzinfo=timezone.utc)}
    with PdfPages(output / "mechanism_comparison.pdf", metadata=metadata) as pdf:
        for case, row in data["cases"].items():
            records = row["edges"] + row["output_checks"]
            height = max(3.5, 2.1 + .45 * len(records))
            fig, axes = plt.subplots(1, 5, figsize=(22, height),
                                     gridspec_kw={"width_ratios": [3, 3, 1.24, 1.07, 1.07]})
            fig.subplots_adjust(left=.025, right=.985, bottom=.22 / height, top=1 - .94 / height,
                                wspace=.15)
            fig.text(.024, 1 - .22 / height, row["title"], fontsize=18, fontweight="bold", va="top")
            fig.text(.024, 1 - .62 / height,
                     "ASPD L12–L19 · Base–Finance archive 56630129 · Exact clean − edited",
                     fontsize=9, va="top")
            for ax, owner in zip(axes, LABELS):
                graph(ax, records, owner)
            pdf.savefig(fig)
            fig.savefig(output / f"{case}.png", dpi=130)
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=HERE / "EVIDENCE.json")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True)
    evidence = read(a.data)
    tables(evidence, a.output)
    figures(evidence, a.output)
