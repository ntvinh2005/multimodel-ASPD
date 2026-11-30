"""Audit Gemma's A/B candidate overlap in historical, exact-anchor Taylor tables."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

A_COMPONENTS = (
    "gemma.L15.mlp_gate/1117",
    "gemma.L15.mlp_down/7417",
    "gemma.L16.v/1529",
)
B_COMPONENTS = ("gemma.L14.mlp_gate/7417", "gemma.L14.mlp_down/27")
PAIRS = [(source, target) for source in B_COMPONENTS for target in A_COMPONENTS]
PAIRS.extend((B_COMPONENTS, *zip(A_COMPONENTS[:-1], A_COMPONENTS[1:], strict=True)))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def a_records(targets, edges):
    with targets.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] == "gemma":
                yield row, None
    with edges.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] == "gemma":
                yield (
                    row,
                    {
                        "source": row["source_component"],
                        "target": row["target_component"],
                        "E": float(row["taylor_E"]),
                        "w": float(row["taylor_w"]),
                        "rank": int(row["parent_rank"]),
                    },
                )


def b_records(path):
    with gzip.open(path, "rt") as file:
        for text in file:
            row = json.loads(text)
            if row["model"] != "gemma":
                continue
            target = row["target"]
            row["target_component"] = target["component"]["id"]
            yield row, None
            for parent in target["parents"]:
                yield (
                    row,
                    {
                        "source": parent["component"]["id"],
                        "target": row["target_component"],
                        "E": parent["E"],
                        "w": parent["w"],
                        "rank": parent["rank"],
                    },
                )


def a_prefixes(path):
    with path.open(newline="") as file:
        return {
            (row["example"], row["anchor"]): row["causal_prefix"]
            for row in csv.DictReader(file)
            if row["model"] == "gemma"
            and row["point"] == "source"
            and row["component"] == A_COMPONENTS[1]
        }


def audit(records, prefixes=None):
    clean_rows = {}
    targets = defaultdict(set)
    graphs = defaultdict(dict)
    for row, edge in records:
        key = (row["example"], row["anchor"])
        point = row.get("point")
        if point is not None and point != "source":
            continue
        targets[key].add(row["target_component"])
        clean_rows[key] = {
            name: row[name]
            for name in ("anchor", "example", "split", "group", "condition", "native_position")
            if name in row
        }
        if edge is not None:
            graphs[key][edge["source"], edge["target"]] = edge

    rows = []
    for source, target in PAIRS:
        direct = []
        via_one = []
        coverage = Counter()
        for key, measured in targets.items():
            if target not in measured:
                continue
            group = clean_rows[key]
            if prefixes is not None and key in prefixes:
                group = {**group, "causal_prefix": prefixes[key]}
            label = "/".join(str(group.get(name, "")) for name in ("split", "condition"))
            coverage[label] += 1
            graph = graphs[key]
            if (source, target) in graph:
                direct.append({**group, **graph[source, target]})
            for a, b in graph:
                if a == source and (b, target) in graph:
                    via_one.append({**group, "edges": [graph[a, b], graph[b, target]]})
        rows.append(
            {
                "source": source,
                "target": target,
                "eligible_measured_targets": sum(coverage.values()),
                "target_coverage": dict(sorted(coverage.items())),
                "direct_count": len(direct),
                "direct_groups": len({r["group"] for r in direct if "group" in r}),
                "direct_distinct_prefixes": len(
                    {r["causal_prefix"] for r in direct if "causal_prefix" in r}
                ),
                "direct_mean_E": mean(r["E"] for r in direct) if direct else None,
                "direct_mean_w": mean(r["w"] for r in direct) if direct else None,
                "via_one_count": len(via_one),
                "via_one_anchor_count": len({r["anchor"] for r in via_one}),
                "direct_witnesses": direct,
                "two_edge_witnesses": via_one,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-export", required=True, type=Path)
    parser.add_argument("--b-export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    a_targets = args.a_export / "taylor_targets.csv"
    a_edges = args.a_export / "taylor_edges.csv"
    a_contributions = args.a_export / "source_contributions.csv"
    b_discovery = args.b_export / "aspd-discovery-taylor.jsonl.gz"
    b_confirmation = args.b_export / "aspd-confirmation-taylor.jsonl.gz"
    result = {
        "scope": "Historical Taylor only. A final source anchors, B measured target anchors.",
        "sha256": {
            path.name: digest(path)
            for path in (a_targets, a_edges, a_contributions, b_discovery, b_confirmation)
        },
        "A": audit(a_records(a_targets, a_edges), a_prefixes(a_contributions)),
        "B_discovery": audit(b_records(b_discovery)),
        "B_historical_confirmation": audit(b_records(b_confirmation)),
    }
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
