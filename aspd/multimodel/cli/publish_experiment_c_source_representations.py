"""Export compact Workbench evidence and render static representations figures."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ("general", "related")
SITES = ("pre", "mid")
MODELS = ("gemma", "smol", "reference", "milsub")
COLORS = ("#2470be", "#30966d", "#a54cbb", "#d47121")


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_gzip(path, value):
    with path.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(value, allow_nan=False).encode(), mtime=0))


def aggregate_diversity(source):
    groups = {}
    for row in source["diversity"]:
        if row["layer"] != "concat":
            key = row["domain"], row["site"], row["space"], row["model"]
            groups.setdefault(key, []).append(row)
    rows = []
    for (domain, site, space, model), values in groups.items():
        record = {
            "domain": domain,
            "site": site,
            "space": space,
            "model": model,
            "effectiveRank": fmean(x["effective_rank"] for x in values),
            "normalizedRank": fmean(x["normalized_effective_rank"] for x in values),
            "stableRank": fmean(x["stable_rank"] for x in values),
            "top8": fmean(x["top_variance"]["8"] for x in values),
            "meanEnergy": fmean(x["common_mean_energy"] for x in values),
        }
        for row in source["diversity"]:
            if row["layer"] == "concat" and (
                row["domain"],
                row["site"],
                row["space"],
                row["model"],
            ) == (domain, site, space, model):
                record["concatEffectiveRank"] = row["effective_rank"]
                break
        rows.append(record)
    return rows


def plots(source, dest):
    for space in ("raw", "l2"):
        fig, axes = plt.subplots(
            2, 2, figsize=(10, 7.5), sharex=True, sharey=True, layout="constrained"
        )
        for i, domain in enumerate(DOMAINS):
            for j, site in enumerate(SITES):
                ax = axes[i, j]
                for color, model in zip(COLORS, MODELS, strict=True):
                    layers = [
                        row
                        for row in source["diversity"]
                        if (row["domain"], row["site"], row["space"], row["model"])
                        == (domain, site, space, model)
                        and row["layer"] != "concat"
                    ]
                    spectra = []
                    for row in layers:
                        mass = np.square(row["singular_values"])
                        portion = mass / mass.sum()
                        spectra.append(portion)
                        ax.plot(
                            np.arange(1, len(portion) + 1),
                            portion,
                            color=color,
                            alpha=0.10,
                            linewidth=0.6,
                        )
                    avg = np.mean(spectra, axis=0)
                    ax.plot(np.arange(1, len(avg) + 1), avg, color=color, label=model)
                ax.set(
                    xscale="log",
                    yscale="log",
                    title=f"{domain.title()} · {site.upper()}",
                    xlabel="Principal direction rank",
                    ylabel="Fraction of centered variance",
                )
                ax.grid(alpha=0.2)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(
            f"Source representations · {'raw encoder inputs' if space == 'raw' else 'L2-normalized layer targets'}"
        )
        fig.savefig(dest / f"singular-spectra-{space}.png", dpi=165)
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.1), layout="constrained")
    for i, domain in enumerate(DOMAINS):
        for j, site in enumerate(SITES):
            for k, pair in enumerate(("A", "B")):
                rec = source["similarity"][domain][site][f"cross/{pair}"]
                ax = axes[i, j * 2 + k]
                chart = ax.imshow(rec["layers"], vmin=0, vmax=1, cmap="viridis")
                ax.set(
                    xticks=range(8),
                    xticklabels=rec["right_layers"],
                    yticks=range(8),
                    yticklabels=rec["left_layers"],
                    title=f"{domain.title()} · {site.upper()} · Pair {pair}",
                    xlabel="SmolLM2" if pair == "A" else "MilSub",
                    ylabel="Gemma" if pair == "A" else "OLMo reference",
                )
    fig.colorbar(chart, ax=axes, shrink=0.75, label="Linear CKA")
    fig.savefig(dest / "cross-model-cka.png", dpi=165)
    plt.close(fig)
    for domain in DOMAINS:
        fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.5), layout="constrained")
        for i, site in enumerate(SITES):
            for j, model in enumerate(MODELS):
                rec = source["similarity"][domain][site][f"within/{model}"]
                chart = axes[i, j].imshow(rec["layers"], vmin=0, vmax=1, cmap="viridis")
                axes[i, j].set(
                    xticks=range(8),
                    xticklabels=rec["right_layers"],
                    yticks=range(8),
                    yticklabels=rec["left_layers"],
                    title=f"{model} · {site.upper()}",
                    xlabel="Native layer",
                    ylabel="Native layer",
                )
        fig.suptitle(f"Within-model layer CKA · {domain}")
        fig.colorbar(chart, ax=axes, shrink=0.75, label="Linear CKA")
        fig.savefig(dest / f"within-model-cka-{domain}.png", dpi=165)
        plt.close(fig)


def publish(root, dest, dashboard):
    source_path = root / "analysis" / "measurements.json"
    source = read(source_path)
    dest.mkdir(parents=True, exist_ok=False)
    plots(source, dest)
    table_bytes = (root / "analysis" / "diversity.csv").read_bytes().replace(b"\r\n", b"\n")
    (dest / "diversity.csv").write_bytes(table_bytes)
    write_gzip(dest / "native-spectra-and-metrics.json.gz", source["diversity"])
    write(dest / "cka.json", source["similarity"])
    write(dest / "precision.json", read(root / "canary.json"))
    compact = {
        "models": source["provenance"]["models"],
        "checkpoints": source["provenance"]["checkpoints"],
        "cohort": source["documents"],
        "inputSha256": sha256(source_path),
        "cells": aggregate_diversity(source),
        "contrasts": source["contrasts"],
        "similarities": [],
        "gates": [],
    }
    for domain in DOMAINS:
        for site in SITES:
            for pair in ("A", "B"):
                record = source["similarity"][domain][site][f"cross/{pair}"]
                compact["similarities"].append(
                    {
                        "domain": domain,
                        "site": site,
                        "pair": pair,
                        "matrix": record["layers"],
                        "leftLayers": record["left_layers"],
                        "rightLayers": record["right_layers"],
                        "concat": record["concatenated"],
                        "samePosition": fmean(record["layers"][i][i] for i in range(8)),
                        "matchedSubset": record["subsample_matched_same_position_mean"],
                        "shuffledSubset": record["subsample_shuffled_same_position_mean"],
                    }
                )
        for checkpoint, checkpoints_by_site in source["checkpoints"][domain].items():
            for site, row in checkpoints_by_site.items():
                compact["gates"].append(
                    {
                        "domain": domain,
                        "site": site,
                        "checkpoint": checkpoint,
                        "concentration": row["concentration"],
                        "ci95": row["conditional_on_observed_pool_support_document_ci95"],
                        "ranks": {
                            stage: values["effective_rank"]
                            for stage, values in row["stage_spectra"].items()
                        },
                        "averageFvu": fmean(
                            fvu for pool in row["pools"] for fvu in pool["activation_fvu"].values()
                        ),
                        "activationFvuByLayer": {
                            key: fmean(pool["activation_fvu"][key] for pool in row["pools"])
                            for key in row["pools"][0]["activation_fvu"]
                        },
                        "frequentVersusRare": row["frequent_versus_rare"],
                        "auxkSelectedFeatures": sum(
                            any(pool["auxk_positive_selection_counts"][i] for pool in row["pools"])
                            for i in range(8192)
                        ),
                    }
                )
    write(dashboard, compact)
    with gzip.open(dest / "gate-feature-moments.csv.gz", "xt", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            (
                "domain",
                "checkpoint",
                "site",
                "feature_index",
                "firings",
                "positive_auxk_selections",
                "raw_mean",
                "raw_variance",
                "normalized_mean",
                "normalized_variance",
            )
        )
        for domain, checkpoints in source["checkpoints"].items():
            for checkpoint, sites in checkpoints.items():
                for site, row in sites.items():
                    cells = row["pools"]
                    counts = np.sum([pool["counts"] for pool in cells], axis=0)
                    aux = np.sum([pool["auxk_positive_selection_counts"] for pool in cells], axis=0)
                    moments = []
                    for key in ("raw", "normalized"):
                        means = np.asarray([pool[f"{key}_mean"] for pool in cells])
                        variances = np.asarray([pool[f"{key}_variance"] for pool in cells])
                        moments.extend(
                            (means.mean(axis=0), variances.mean(axis=0) + means.var(axis=0))
                        )
                    for i, values in enumerate(zip(counts, aux, *moments, strict=True)):
                        table.writerow((domain, checkpoint, site, i, *values))
    write_gzip(
        dest / "checkpoint-stage-spectra.json.gz",
        {
            domain: {
                checkpoint: {site: row["stage_spectra"] for site, row in sites.items()}
                for checkpoint, sites in checkpoints.items()
            }
            for domain, checkpoints in source["checkpoints"].items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-output", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--dashboard", required=True, type=Path)
    args = parser.parse_args()
    publish(args.job_output, args.destination, args.dashboard)


if __name__ == "__main__":
    main()
