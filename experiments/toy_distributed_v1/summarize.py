"""Summarize sealed carry contrasts, contextual edges and native references."""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from experiments.toy_completion_v1.audit import sha256, write_json

from .run import FUNCTIONS, load_json, specific

GROUP = ("compact_read", "compact_minus_random_read", "compact_minus_irrelevant_read",
         "compact_minus_norm_read", "compact_removal", "compact_minus_norm_removal")
PATH = ("graph_joint_read", "graph_joint_ablation", "graph_minus_norm_read",
        "graph_minus_norm_removal", "restoration_vs_random", "pathway_blocking")


def statistic(x, indices):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite effect")
    sampled = x[indices].mean(axis=1)
    bounds = np.quantile(sampled, [.005, .025, .975, .995]).tolist()
    return dict(mean=float(x.mean()), ci95=bounds[1:3], ci99=[bounds[0], bounds[3]], n=len(x))


def report_row(raw):
    measures = {key: np.asarray(value) for key, value in raw["effects"].items()}
    n = len(measures["compact_read"][0])
    rng = np.random.default_rng(3134)
    draw = rng.integers(n, size=(8000, n))
    stats = {key: dict(required=statistic(value[0], draw), blocked=statistic(value[1], draw),
                      specific=statistic(specific(value), draw))
             for key, value in measures.items()}
    edges = []
    for e in raw["edges"]:
        finite, gradient = np.asarray(e["finite"]), np.asarray(e["first_order"])
        edge = {k: v for k, v in e.items() if k not in ("finite", "first_order")}
        edge.update(finite=statistic(finite, draw), first_order=statistic(gradient, draw),
                    mean_abs_finite=float(np.abs(finite).mean()),
                    absolute_approximation_error=float(np.abs(gradient - finite).mean()))
        edges.append(edge)
    individual = []
    for single in raw["individual"]:
        individual.append(dict(node=single["node"], **{
            key: statistic(specific(np.asarray(value)), draw)
            for key, value in single["effects"].items()
        }))
    group = all(stats[key]["specific"]["ci99"][0] > 0 for key in GROUP)
    partial_path = all(key in stats and stats[key]["specific"]["ci99"][0] > 0 for key in PATH)
    return dict(effects=stats, edges=edges, individuals=individual, group_evidence=group,
                distributed_advantage=group and stats["compact_minus_single_read"]["specific"]["ci99"][0] > 0,
                partial_path_evidence=partial_path,
                broad_effect_retained=stats["compact_minus_90pct_broad_read"]["specific"]["ci95"][0] >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", required=True, type=Path)
    parser.add_argument("--confirmation", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = load_json(args.discovery / "plan.json")
    manifest = load_json(args.confirmation / "manifest.json")
    assert not plan["manifest"]["smoke"] and not manifest["smoke"]
    assert sha256(args.discovery / "plan.json") == manifest["sealed_plan"]
    with args.reference.open() as handle:
        refs = {(r["mechanism"], int(r["model"])): r for r in csv.DictReader(handle)}
    rows = []
    for index, function in enumerate(FUNCTIONS):
        for model in range(1, 11):
            checks = [(4, index), (6, index)] + ([(6, n) for n in range(2, 5)] if index else [])
            key = f"{function}:M{model}"
            group = plan["groups"][key]
            reported = []
            for digit, chain in checks:
                path = args.confirmation / f"{function}_M{model}_d{digit}_r{chain}.json"
                data = report_row(load_json(path))
                reported.append(dict(digit=digit, chain=chain, source_sha256=sha256(path), **data))
            rows.append(dict(function=function, model=model, reference=refs[function, model],
                             group=group["compact"], best_single=group["strongest"],
                             broad_count=len(group["broad"]), graph=group["graph"], confirmation=reported))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "summary.json", dict(discovery=plan["manifest"], confirmation=manifest,
        confirmation_inputs_sha256=sha256(args.confirmation / "inputs.json"),
        reference_sha256=sha256(args.reference), bootstrap_draws=8000, rows=rows))
    with (args.out / "model_effects.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["function", "model", "digit", "chain", "effect", "arm", "mean", "lo95", "hi95", "lo99", "hi99", "n"])
        for row in rows:
            for context in row["confirmation"]:
                for effect, arms in context["effects"].items():
                    for arm, stat in arms.items():
                        writer.writerow([row["function"],row["model"],context["digit"],context["chain"],
                                         effect,arm,stat["mean"],*stat["ci95"],*stat["ci99"],stat["n"]])
    for directory, stage in ((args.discovery, "discovery"), (args.confirmation, "confirmation")):
        target = args.out / stage
        target.mkdir()
        for path in sorted(directory.glob("*.json")):
            with (target / (path.name + ".gz")).open("wb") as file:
                with gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0) as gz:
                    gz.write(path.read_bytes())


if __name__ == "__main__":
    main()
