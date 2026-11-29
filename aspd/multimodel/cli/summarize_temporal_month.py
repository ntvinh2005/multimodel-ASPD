"""Analyze sealed month-retrieval artifacts without replaying frozen models."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.cluster_temporal_format import SUPPORT, THRESHOLD, distributions
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, paired_ci, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.discovery.shared_reference_ot import (
    complete_partition,
    dissimilarities,
    unit_reference,
)
from aspd.multimodel.posthoc.artifacts import write_json

MODELS = ("gemma", "smol", "granite")
SPLITS = ("discovery", "confirmation")


def independent_summary(items):
    groups = defaultdict(list)
    for group, value in items:
        groups[group].append(value)
    return paired_ci([float(np.mean(v)) for v in groups.values()])


def native_table(root):
    m, digest = sealed(root)
    plan = json.loads((root / "head_plan.json").read_text())
    observed = list(jsonl(root / "interventions.jsonl"))
    coordinates = {r["id"]: r for r in jsonl(root / "coordinates.jsonl")}
    summary = json.loads((root / "paired_controls.json").read_text())
    witnesses, selectivity = [], []
    selected = defaultdict(list)
    for f, choices in plan.items():
        for c in choices:
            selected[(f, c["layer"], c["head"], c["destination"])].append(c["selector"])
    masses = defaultdict(list)
    with gzip.open(root / "attention.jsonl.gz", "rt") as file:
        for line in file:
            row = json.loads(line)
            key = (row["format"], row["layer"], row["head"], row["destination"])
            if key in selected and row["suffix"] == -1:
                masses[key].append(row)
    for key, selectors in selected.items():
        f, layer, head, target = key
        for suffix in (-1, 0):
            cases = [
                r
                for r in observed
                if (r["format"], r["selector"], r["suffix"]) == (f, selectors[0], suffix)
            ]
            donor = [r for r in cases if r["arm"] == "cross_format_changed_month"]
            clean = {r["example"]: r for r in cases if r["arm"] == "identity"}
            controls = [
                s
                for s in summary
                if (s["format"], s["selector"], s["suffix"]) == (f, selectors[0], suffix)
            ]
            baseline = {r["example"]: r for r in cases if r["arm"] == "cross_format_same_month"}
            selectivity.append(
                {
                    "model": m["model"],
                    "split": m["split"],
                    "format": f,
                    "layer": layer,
                    "head": head,
                    "destination": target,
                    "selectors": selectors,
                    "suffix": suffix,
                    "clean_correct": sum(r["clean_margin"] > 0 for r in clean.values()),
                    "examples": len(clean),
                    "donor_flips": sum(
                        r["identity_margin"] > 0 > r["patched_margin"] for r in donor
                    ),
                    "cross_format_margin_change": independent_summary(
                        (r["group"], r["margin_change"]) for r in donor
                    ),
                    "same_month_margin_change": independent_summary(
                        (r["group"], r["margin_change"]) for r in baseline.values()
                    ),
                    "month_removal_margin_change": independent_summary(
                        (r["group"], r["margin_change"]) for r in cases if r["arm"] == "month_zero"
                    ),
                    "max_noop_margin_discrepancy": max(
                        abs(r["identity_error"]) for r in clean.values()
                    ),
                    "month_mass": (
                        independent_summary((r["group"], r["mass"]["month"]) for r in masses[key])
                        if suffix == -1
                        else None
                    ),
                    "paired_controls": {
                        f"{c['arm']} vs {c['control']}": c["paired_margin_change"] for c in controls
                    },
                }
            )
            if suffix == -1 and donor:
                # A deterministic showcase of one matched intervention, not a performance statistic.
                item = min(donor, key=lambda r: r["example"])
                recipient = coordinates[item["example"]]
                d = coordinates[item["donor"]]
                witnesses.append(
                    {
                        **{
                            k: item[k]
                            for k in (
                                "example",
                                "donor",
                                "layer",
                                "head",
                                "destination",
                                "source_indices",
                                "receiver_index",
                                "donor_source_indices",
                                "donor_receiver_index",
                                "identity_margin",
                                "patched_margin",
                                "delta_norm",
                            )
                        },
                        "recipient_date": recipient["date"],
                        "donor_date": d["date"],
                        "format": f,
                        "model": m["model"],
                        "split": m["split"],
                        "source_native_ids": [
                            recipient["native_tokens"][i] for i in item["source_indices"]
                        ],
                        "query_anchor": recipient["anchors"]["query"]
                        if target == "query"
                        else None,
                    }
                )
    return m, digest, selectivity, witnesses


def aspd_data(root):
    meta, digest = sealed(root)
    components = json.loads((root / "components.json").read_text())
    anchors = list(jsonl(root / "anchors.jsonl"))
    if len({r["anchor_id"] for r in anchors}) != len(anchors):
        raise ValueError("multiple rows reused a canonical anchor")
    with np.load(root / "values.npz") as f:
        arrays = {k: f[k] for k in ("coefficient", "normalized", "reference")}
        if f["anchors"].tolist() != [r["anchor_id"] for r in anchors] or f[
            "component_ids"
        ].tolist() != [c["id"] for c in components]:
            raise ValueError("measured ASPD axes do not match exact identities")
    return meta, digest, components, anchors, arrays


def pair_rows(root, table):
    for r in jsonl(root / "value_receivers.jsonl"):
        for j, a in enumerate(r["v"]):
            for k, b in enumerate(r["o"]):
                yield {
                    **{
                        key: r[key]
                        for key in (
                            "model",
                            "layer",
                            "example",
                            "group",
                            "format",
                            "source_anchor",
                            "target_anchor",
                            "source_position",
                            "target_position",
                            "roles",
                        )
                    },
                    "source": a,
                    "target": b,
                    "joint_active": r["source_support"][j] and r["target_support"][k],
                    "delta_e": r["delta_o"][j][k],
                    "abs_normalized_receiver_change": (
                        abs(r["delta_o"][j][k]) * table[b]["write_norm"] / table[b]["sigma"]
                    ),
                    "e_v": r["v_coefficient"][j],
                    "v_contribution": abs(r["v_coefficient"][j])
                    * table[a]["write_norm"]
                    / table[a]["sigma"],
                    "e_o": r["o_clean"][k],
                    "o_native_clean_discrepancy": r["o_clean"][k] - r["o_archived_clean"][k],
                }


def month_cohorts(pairs):
    cohorts = defaultdict(list)
    for p in pairs:
        if "month" in p["roles"]:
            cohorts[p["source"], p["target"], p["format"]].append(p)
    return cohorts


def exact_position(row):
    return row["source_anchor"], row["target_anchor"]


def jointly_matched(candidate, control):
    support = {exact_position(row): row for row in control if row["joint_active"]}
    return [
        (row, support[exact_position(row)])
        for row in candidate
        if row["joint_active"] and exact_position(row) in support
    ]


def screen_values(pairs):
    cohorts = month_cohorts(pairs)
    out = []
    by_model = defaultdict(list)
    for key, evidence in cohorts.items():
        active = {r["group"] for r in evidence if r["joint_active"]}
        if len(active) < 3:
            continue
        magnitude = independent_summary(
            (r["group"], r["abs_normalized_receiver_change"]) for r in evidence
        )
        if magnitude["mean"] > 0:
            example = evidence[0]
            by_model[example["model"], example["format"]].append((magnitude["mean"], key, active))
    for (model, fmt), candidates in sorted(by_model.items()):
        for _, (a, b, _), groups in sorted(candidates, key=lambda x: (-x[0], x[1]))[:3]:
            evidence = cohorts[a, b, fmt]
            layer = evidence[0]["layer"]
            control_options = []
            for key, rows in cohorts.items():
                if key[2] != fmt or key[0] == a or key[1] == b:
                    continue
                if (rows[0]["model"], rows[0]["layer"]) != (model, layer):
                    continue
                joint = jointly_matched(evidence, rows)
                matched = len({p["group"] for p, _ in joint})
                if matched:
                    adjustment = np.mean(
                        [abs(p["v_contribution"] - q["v_contribution"]) for p, q in joint]
                    )
                    control_options.append((-matched, adjustment, key))
            ctrl = min(control_options, default=None)
            out.append(
                {
                    "source": a,
                    "target": b,
                    "format": fmt,
                    "discovery_active_groups": len(groups),
                    "control": list(ctrl[2][:2]) if ctrl else None,
                    "discovery_control_overlap": -ctrl[0] if ctrl else 0,
                }
            )
    return out


def signed_edges(root):
    for graph in jsonl(root / "taylor.jsonl"):
        for model, measures in graph["models"].items():
            for target in measures:
                for edge in target["parents"]:
                    yield {
                        **{
                            k: graph[k]
                            for k in ("example", "group", "format", "anchor_id", "roles", "pool")
                        },
                        "position": graph["positions"][model],
                        "model": model,
                        "source": edge["component"]["id"],
                        "target": target["component"]["id"],
                        "E": edge["E"],
                        "w": edge["w"],
                        "parent_rank": edge["rank"],
                    }


def join_at_receiver(pairs, edges):
    outgoing = defaultdict(list)
    for e in edges:
        outgoing[e["model"], e["anchor_id"], e["source"]].append(e)
    for p in pairs:
        if p["delta_e"] != 0 and "month" in p["roles"]:
            for edge in outgoing.get((p["model"], p["target_anchor"], p["target"]), ()):
                yield {"value_receiver": p, "same_anchor_taylor": edge}


def aspd_summary(roots, out):
    d, c = (aspd_data(r) for r in roots)
    meta, digest, components, anchors, arrays = d
    cm, cdig, confirm_components, confirm_anchors, confirm_arrays = c
    if cm["cohortSha256"] != digest or components != confirm_components:
        raise ValueError("confirmation changed the frozen ASPD component cohort")
    by_id = {member["id"]: member for member in components}
    all_pairs = [list(pair_rows(root, by_id)) for root in roots]
    candidates = screen_values(all_pairs[0])
    chosen = {(x["source"], x["target"], x["format"]): x for x in candidates}
    edge_sets = [list(signed_edges(root)) for root in roots]
    month_links = []
    for stage, pairs, edges in zip(SPLITS, all_pairs, edge_sets, strict=True):
        _write_jsonl(out / f"{stage}-taylor.jsonl", edges)
        joined = list(join_at_receiver(pairs, edges))
        _write_jsonl(out / f"{stage}-joined-paths.jsonl", joined)
        groups = month_cohorts(pairs)
        selected_rows = []
        for (a, b, fmt), plan in sorted(chosen.items()):
            arm = groups.get((a, b, fmt), [])
            active = [r for r in arm if r["joint_active"]]
            control = groups.get((*plan["control"], fmt), []) if plan["control"] else []
            joint = jointly_matched(arm, control)
            selected_rows.extend(arm)
            selected_rows.extend(control)
            month_links.append(
                {
                    "split": stage,
                    "source": a,
                    "target": b,
                    "format": fmt,
                    "tested_positions": len(arm),
                    "control": plan["control"],
                    "paired_active_control_difference": independent_summary(
                        (
                            p["group"],
                            p["abs_normalized_receiver_change"]
                            - q["abs_normalized_receiver_change"],
                        )
                        for p, q in joint
                    ),
                    "jointly_active_positions": len(active),
                    "active_groups": len({r["group"] for r in active}),
                    "all_positions": independent_summary((r["group"], r["delta_e"]) for r in arm),
                    "active_positions": independent_summary(
                        (r["group"], r["delta_e"]) for r in active
                    ),
                    "active_normalized_change": independent_summary(
                        (r["group"], r["abs_normalized_receiver_change"]) for r in active
                    ),
                }
            )
        _write_jsonl(
            out / f"{stage}-selected-value-receivers.jsonl",
            selected_rows,
        )
    dists = distributions(components, anchors, arrays["coefficient"])
    conf_dists = distributions(components, confirm_anchors, confirm_arrays["coefficient"])
    shortlist = {x[k] for x in candidates for k in ("source", "target")}
    for model in MODELS:
        for role in ("month", "date_completion", "query"):
            positions = [i for i, r in enumerate(anchors) if role in r["roles"]]
            ordered = sorted(
                (
                    (-float(np.mean(arrays["normalized"][positions, i])), member["id"])
                    for i, member in enumerate(components)
                    if positions and member["model"] == model and dists[member["id"]][1] >= SUPPORT
                ),
            )
            shortlist.update(member for _, member in ordered[:3])
    order = sorted(k for k in shortlist if dists[k][1] >= SUPPORT)
    ref = unit_reference(arrays["reference"])
    matrix = dissimilarities([dists[k][0] for k in order], ref)
    partition = (
        complete_partition(matrix, THRESHOLD)[1] if len(order) > 1 else [[0]] if order else []
    )
    with (out / "semantic-ot-distances.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["component", *order])
        writer.writerows([key, *row] for key, row in zip(order, matrix, strict=True))
    write_json(
        out / "semantic-ot.json",
        {
            "support": SUPPORT,
            "threshold": THRESHOLD,
            "included": order,
            "excluded_discovery_coverage": sorted(shortlist - set(order)),
            "clusters": [
                {
                    "members": [order[j] for j in g],
                    "discovery_diameter": float(matrix[np.ix_(g, g)].max()),
                    "heldout_independent_groups": {order[j]: conf_dists[order[j]][1] for j in g},
                }
                for g in partition
            ],
            "heldout_catalog_qualified": (
                bool(order)
                and all(conf_dists[k][1] >= 10 for k in order)
                and float(np.mean([conf_dists[k][1] for k in order])) >= 20
            ),
        },
    )
    write_json(out / "component-table.json", components)
    write_json(
        out / "component-coverage.json",
        {
            "discovery": json.loads((roots[0] / "coverage.json").read_text()),
            "confirmation": json.loads((roots[1] / "coverage.json").read_text()),
            "counts_by_model": dict(Counter(c["model"] for c in components)),
            "frozen_candidates": candidates,
            "value_receiver_summary": month_links,
            "runtime": {
                "discovery": meta["elapsed_seconds"],
                "confirmation": cm["elapsed_seconds"],
            },
            "seals": {"discovery": digest, "confirmation": cdig},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--without-aspd", action="store_true")
    parser.add_argument("--without-receiver", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    all_stats, all_witnesses, records, receivers = [], [], {}, []
    prefix = str(args.run_prefix)
    for stage in SPLITS:
        for model in MODELS:
            root = Path(f"{prefix}-{stage}-{model}")
            meta, digest, stats, witnesses = native_table(root)
            records[root.name] = {
                "seal": digest,
                "bytes": sum(f.stat().st_size for f in root.iterdir() if f.is_file()),
                **{k: meta[k] for k in ("elapsed_seconds", "peak_rss_kib", "peak_gpu_bytes")},
            }
            all_stats.extend(stats)
            all_witnesses.extend(witnesses)
            if not args.without_receiver:
                path = Path(f"{prefix}-receiver-{stage}-{model}")
                m, sha = sealed(path)
                if m["nativeTraceSha256"] != digest:
                    raise ValueError("native receiver evidence came from another trace")
                records[path.name] = {
                    "seal": sha,
                    "bytes": sum(f.stat().st_size for f in path.iterdir() if f.is_file()),
                    **{k: m[k] for k in ("elapsed_seconds", "peak_rss_kib", "peak_gpu_bytes")},
                }
                receivers.extend(
                    {"model": model, "split": stage, **row}
                    for row in json.loads((path / "summary.json").read_text())
                )
    write_json(args.output / "native-intervention-summary.json", all_stats)
    write_json(args.output / "native-witnesses.json", all_witnesses)
    if receivers:
        _write_jsonl(args.output / "native-receiver-summary.jsonl", receivers)
    if not args.without_aspd:
        aspd_summary([Path(f"{prefix}-aspd-{s}") for s in SPLITS], args.output)
    write_json(args.output / "raw-provenance.json", records)
    seal(
        args.output,
        {"status": "measured-aggregate", "native_artifacts": list(records)},
        sorted(p.name for p in args.output.iterdir() if p.is_file()),
    )


if __name__ == "__main__":
    main()
