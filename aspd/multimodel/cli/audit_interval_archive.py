"""Audit only Experiment C from the sealed Phase 2 caches."""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from aspd.multimodel.discovery.semantic_supernodes import Distribution
from aspd.multimodel.discovery.shared_reference_ot import (
    complete_partition,
    dissimilarities,
    top_anchors,
    unit_reference,
)
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json

CHECKPOINT = "735cd57374090db7c0145315d01d9f447799a77a37941d66e4bbeafa412b4969"
MODELS = ("gemma", "smol", "granite")
ROLES = ("first_endpoint", "separator", "second_endpoint", "query")
OT_THRESHOLD = 0.012002102680746701
SEED_EDGES = {
    "gemma": ("gemma.L16.mlp_gate/4783", "gemma.L16.mlp_down/4089"),
    "smol": ("smol.L08.mlp_up/4783", "smol.L08.mlp_down/4089"),
    "granite": ("granite.L17.mlp_gate/4783", "granite.L17.mlp_down/4089"),
}
CONTRASTS = {
    "temporal_minus_product": ("domain_temporal", "domain_product"),
    "price_minus_product": ("domain_price", "domain_product"),
    "distance_minus_product": ("domain_distance", "domain_product"),
    "numeric_range_minus_mentions": ("domain_numeric", "unrelated"),
    "change_first": ("different_start", "domain_numeric"),
    "change_second": ("different_end", "domain_numeric"),
    "shift_same_width": ("same_width", "domain_numeric"),
    "change_wording": ("between", "domain_numeric"),
    "reverse": ("reversed", "domain_numeric"),
    "zero_width": ("equal", "domain_numeric"),
}


def read(path):
    return json.loads(path.read_text())


def sealed(root, marker):
    manifest = root / "manifest.json"
    if (root / marker).read_text().strip() != sha256_file(manifest):
        raise ValueError(f"Invalid manifest seal: {root}")
    result = read(manifest)
    if result["checkpointSha256"] != CHECKPOINT:
        raise ValueError(f"Unexpected checkpoint: {root}")
    return result


def verified(root, manifest, name):
    path = root / name
    if sha256_file(path) != manifest["artifacts"][name]:
        raise ValueError(f"Artifact digest mismatch: {path}")
    return path


def load(root, preparation, split):
    manifest, prep = sealed(root, "COMPLETE"), sealed(preparation, "PREPARED")
    if (
        manifest["split"] != split
        or not manifest["completeSplit"]
        or manifest["preparationSha256"] != sha256_file(preparation / "manifest.json")
    ):
        raise ValueError("Wrong split or preparation")
    known = {}
    for line in verified(preparation, prep, f"{split}.jsonl").open():
        row = json.loads(line)
        if row["example"]["family"] == "interval":
            known[row["example"]["example_id"]] = row
    cohort = read(verified(root, manifest, "cohort.json"))
    groups, examples = defaultdict(dict), []
    for pool in manifest["pools"]:
        if not any(key in known for key in pool["examples"]):
            continue
        stem = pool["id"]
        path = verified(root, manifest, f"{stem}.json.gz")
        payload = json.loads(gzip.decompress(path.read_bytes()))
        if (payload["dataset"], payload["checkpoint"], payload["pool"]) != (
            manifest["dataset"],
            CHECKPOINT,
            stem,
        ):
            raise ValueError("Measured dataset, checkpoint or pool changed")
        with np.load(verified(root, manifest, f"{stem}.npz"), allow_pickle=False) as data:
            columns = data["components"].tolist()
            matrix = data["coefficients"]
            references = data["reference"]
            anchor_ids = data["anchors"].tolist()
        if set(columns) != set(cohort) or matrix.shape != (len(anchor_ids), len(columns)):
            raise ValueError("Wrong component axis")
        if (
            references.shape != (len(anchor_ids), 1024)
            or not np.isfinite(matrix).all()
            or not np.isfinite(references).all()
        ):
            raise ValueError("Missing or invalid cached coefficients or encoder references")
        for example in payload["examples"]:
            if example["example_id"] not in known:
                continue
            original = known[example["example_id"]]
            if example["prompt"] != original["example"]["prompt"]:
                raise ValueError("Example text differs")
            roles = {}
            for point, expected in zip(
                example["positions"], original["alignment"]["anchors"], strict=True
            ):
                i = point["row"]
                anchor = point["anchor_id"]
                if (
                    anchor != anchor_ids[i]
                    or anchor != expected["anchor_id"]
                    or point["native"] != expected["positions"]
                    or point["prefixSha256"] != expected["canonical_prefix_sha256"]
                    or point["pool"] != stem
                ):
                    raise ValueError("Wrong anchor or token positions in the coefficient join")
                point["coeff"] = dict(zip(columns, matrix[i].tolist(), strict=True))
                point["graph"] = payload["graphs"].get(anchor, {})
                point["ref"] = references[i]
                tags = list(point["roles"])
                if point["final"]:
                    tags.append("query")
                for tag in tags:
                    if tag in ROLES:
                        roles[tag] = point
            example["role_points"] = roles
            group, condition = example["group_id"], example["condition"]
            if condition in groups[group]:
                raise ValueError("Duplicate condition in matched group")
            groups[group][condition] = example
            examples.append(example)
    if len(examples) != len(known):
        raise ValueError("Incomplete interval archive")
    return manifest, cohort, groups, examples


def norm(c, point):
    return abs(point["coeff"][c["id"]]) * c["writeNorm"] / c["sigma"]


def support(c, point):
    site, feature = c["gate"].split("/")
    return dict(zip(point[site]["active_gate_ids"], point[site]["values"], strict=True)).get(
        int(feature), 0.0
    )


def stats(values):
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    a = np.array(values)
    draws = np.random.default_rng(47834089).choice(a, size=(1500, len(a)), replace=True).mean(1)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def contrast(c, groups, role, conditions):
    a, b = conditions
    diffs = []
    for rows in groups.values():
        left, right = (rows[name]["role_points"].get(role) for name in (a, b))
        if left is None or right is None:
            continue
        diffs.append(norm(c, left) - norm(c, right))
    return stats(diffs)


def component_report(c, groups, examples):
    roles = {}
    for role in ROLES:
        for condition in sorted({e["condition"] for e in examples}):
            selected = [
                e["role_points"][role]
                for e in examples
                if e["condition"] == condition and role in e["role_points"]
            ]
            if not selected:
                continue
            codes = [support(c, p) for p in selected]
            roles[f"{condition}/{role}"] = {
                "n": len(selected),
                "active": sum(g > 0 for g in codes),
                "continuous_mean": statistics.mean(codes),
                "signed_coefficient_mean": statistics.mean(p["coeff"][c["id"]] for p in selected),
                "normalized_mean": statistics.mean(norm(c, p) for p in selected),
            }
    return {
        "component": c,
        "by_position": roles,
        "second_endpoint_contrasts": {
            name: contrast(c, groups, "second_endpoint", pair) for name, pair in CONTRASTS.items()
        },
    }


def rank_components(cohort, groups):
    ranks = {}
    for model in MODELS:
        eligible = [c for c in cohort.values() if c["model"] == model]
        # Independent per-model nomination. Negative effects are preserved in the report.
        ranks[model] = {}
        for name, pair in CONTRASTS.items():
            rows = [
                {"id": c["id"], **contrast(c, groups, "second_endpoint", pair)} for c in eligible
            ]
            ranks[model][name] = sorted(
                (r for r in rows if r["mean"] is not None), key=lambda r: (-abs(r["mean"]), r["id"])
            )[:5]
    return ranks


def graph_report(examples, selected):
    opportunities, edges, chains = defaultdict(set), defaultdict(list), defaultdict(list)
    graph_counts = Counter()
    for e in examples:
        for role, p in e["role_points"].items():
            for model, records in p["graph"].items():
                if not records:
                    continue
                key = (model, e["condition"], role)
                graph_counts[key] += 1
                observed = {}
                for target in records:
                    a = target["component"]
                    if a["modelId"] != model:
                        raise ValueError("Readout belongs to another model")
                    opportunities[(*key, a["id"])].add(e["group_id"])
                    for parent in target["parents"]:
                        b = parent["component"]
                        if b["modelId"] != model:
                            raise ValueError("Edge crosses models")
                        edge = (b["id"], a["id"])
                        exact = {
                            "anchor": p["anchor_id"],
                            "pool": p["pool"],
                            "example": e["example_id"],
                            "group": e["group_id"],
                            "native": p["native"][model],
                            "E": parent["E"],
                            "w": parent["w"],
                        }
                        observed[edge] = exact
                        if set(edge) & selected[model]:
                            edges[(*key, *edge)].append(exact)
                source, target = SEED_EDGES[model]
                if (source, target) not in observed:
                    continue
                for left, center in observed:
                    if center == source:
                        chains[(*key, left, source, target)].append(
                            [observed[left, source], observed[source, target]]
                        )
                    if left == target:
                        chains[(*key, source, target, center)].append(
                            [observed[source, target], observed[target, center]]
                        )
    return {
        "edge_rows": [
            {
                "model": m,
                "condition": c,
                "role": role,
                "source": b,
                "target": a,
                "target_assayed_groups": len(opportunities[m, c, role, a]),
                "graph_groups": graph_counts[m, c, role],
                "observed_groups": len({r["group"] for r in rows}),
                "mean_w_when_retained": statistics.mean(r["w"] for r in rows),
                "witnesses": rows,
            }
            for (m, c, role, b, a), rows in sorted(edges.items())
        ],
        "seed_opportunities": [
            {
                "model": m,
                "condition": c,
                "role": role,
                "target_assayed": len(opportunities[m, c, role, SEED_EDGES[m][1]]),
                "upstream_assayed": len(opportunities[m, c, role, SEED_EDGES[m][0]]),
                "graphs": n,
                "seed_retained": len(edges[m, c, role, *SEED_EDGES[m]]),
            }
            for (m, c, role), n in sorted(graph_counts.items())
        ],
        "same_anchor_seed_extensions": [
            {
                "model": m,
                "condition": c,
                "role": role,
                "nodes": [a, b, d],
                "observed_groups": len({r[0]["group"] for r in rows}),
                "witnesses": rows,
            }
            for (m, c, role, a, b, d), rows in sorted(chains.items())
        ],
    }


def ot_distributions(examples, cohort, ids):
    # Use the same mass, reference, support count and deduplication on this C-only
    # population of exact marked interval positions. Do not use the common query.
    positions = [
        (e, p) for e in examples for role, p in e["role_points"].items() if role != "query"
    ]
    references = unit_reference(np.stack([p["ref"] for _, p in positions]))
    distributions, coverage, witnesses = {}, {}, {}
    for component in ids:
        norm_u = cohort[component]["writeNorm"]
        unique = {}
        for i, (e, p) in enumerate(positions):
            value = abs(p["coeff"][component]) * norm_u
            if value == 0:
                continue
            prefix = " ".join(e["prompt"][: p["character_boundary"]].split()).casefold()
            if prefix not in unique or value > unique[prefix][1]:
                unique[prefix] = (i, value)
        by_anchor = {positions[i][1]["anchor_id"]: (i, mass) for i, mass in unique.values()}
        selected = top_anchors(((anchor, v[1]) for anchor, v in by_anchor.items()), 8)
        coverage[component] = len({positions[i][0]["example_id"] for i, _ in unique.values()})
        if selected:
            indices = [by_anchor[a][0] for a, _ in selected]
            distributions[component] = Distribution(
                np.asarray(indices), np.asarray([v for _, v in selected])
            )
            witnesses[component] = [positions[i][1]["anchor_id"] for i in indices]
    return distributions, coverage, witnesses, references


def archive_ot(discovery, heldout, cohort, ids):
    d, dc, dw, dr = ot_distributions(discovery, cohort, ids)
    keys = [c for c in ids if c in d]
    if not keys:
        return {"clusters": [], "unmatched_no_support": ids}
    primary = dissimilarities([d[c] for c in keys], dr)
    _, partition = complete_partition(primary, OT_THRESHOLD) if len(keys) > 1 else (None, [[0]])
    h, hc, hw, hr = ot_distributions(heldout, cohort, keys)
    eligible = [c for c in keys if hc[c] >= 10]
    global_mean = statistics.mean(hc[c] for c in eligible) if eligible else 0
    idx = {c: i for i, c in enumerate(eligible)}
    replica = (
        dissimilarities([h[c] for c in eligible], hr)
        if len(eligible) > 1 and global_mean >= 20
        else None
    )
    clusters = []
    for members in partition:
        group = [keys[i] for i in members]
        fit = max((float(primary[i, j]) for i, j in combinations(members, 2)), default=0)
        audit = (
            max(float(replica[idx[a], idx[b]]) for a, b in combinations(group, 2))
            if replica is not None and len(group) > 1 and all(c in idx for c in group)
            else None
        )
        clusters.append(
            {
                "members": group,
                "discovery_diameter": fit,
                "confirmation_diameter": audit,
                "models": sorted({cohort[c]["model"] for c in group}),
            }
        )
    return {
        "threshold": OT_THRESHOLD,
        "clusters": clusters,
        "discovery_coverage": dc,
        "confirmation_coverage": hc,
        "confirmation_mean_eligible": global_mean,
        "discovery_support": dw,
        "confirmation_support": hw,
        "unmatched_no_support": sorted(set(ids) - set(keys)),
        "component_order": keys,
        "discovery_ot": primary.tolist(),
    }


def run(args):
    discovery = load(args.discovery, args.prepared, "discovery")
    confirmation = load(args.confirmation, args.prepared, "heldout")
    if discovery[1] != confirmation[1]:
        raise ValueError("Archived measurements use different component columns")
    cohort = discovery[1]
    rankings = rank_components(cohort, discovery[2])
    ids = sorted(
        {c for pair in SEED_EDGES.values() for c in pair if c in cohort}
        | {
            ranks[name][0]["id"]
            for ranks in rankings.values()
            for name in (
                "temporal_minus_product",
                "price_minus_product",
                "numeric_range_minus_mentions",
                "change_first",
                "change_second",
                "reverse",
            )
        }
    )
    seeds = [c for c in cohort if c.endswith(("/4783", "/4089"))]
    selected = {m: {c for c in [*ids, *SEED_EDGES[m]] if c.startswith(m + ".")} for m in MODELS}
    splits = {}
    for name, (manifest, _, groups, examples) in zip(
        ("discovery", "heldout"), (discovery, confirmation), strict=True
    ):
        splits[name] = {
            "groups": len(groups),
            "examples": len(examples),
            "runtime": manifest["runtime"],
            "elapsed": manifest["elapsedSeconds"],
            "profiles": {
                c: component_report(cohort[c], groups, examples) for c in sorted(set(ids + seeds))
            },
            "graphs": graph_report(examples, selected),
        }
    result = {
        "checkpoint": CHECKPOINT,
        "candidates": ids,
        "discovery_rankings": rankings,
        "splits": splits,
        "ot": archive_ot(discovery[3], confirmation[3], cohort, ids),
        "provenance": {
            str(p): sha256_file(p / "manifest.json")
            for p in (args.prepared, args.discovery, args.confirmation)
        },
    }
    args.output.mkdir()
    write_json(args.output / "audit.json", result)
    # Selected before reading confirmation contrasts. Token traces use exact cached
    # offsets and no interpolation, including across unaligned native tokens.
    render_token_traces(args.output, confirmation[3], cohort)
    write_json(args.output / "COMPLETE", {p.name: sha256_file(p) for p in args.output.iterdir()})


def render_token_traces(output, examples, cohort):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prompts = [
        e
        for e in examples
        if e["group_id"].endswith("/000")
        and e["condition"]
        in (
            "domain_temporal",
            "domain_price",
            "domain_product",
            "domain_distance",
            "domain_numeric",
        )
    ]
    for model, ids in SEED_EDGES.items():
        components = [cohort[c] for c in ids if c in cohort]
        if not components or not prompts:
            continue
        fig, axes = plt.subplots(
            len(prompts), 1, figsize=(14, 2.15 * len(prompts)), squeeze=False, layout="constrained"
        )
        for ax, e in zip(axes[:, 0], prompts, strict=True):
            origin = (
                next(
                    p["native"][model]["token_index"]
                    for p in e["positions"]
                    if "first_endpoint" in p["roles"]
                )
                - 3
            )
            points = [p for p in e["positions"] if p["native"][model]["token_index"] >= origin]
            x = [p["native"][model]["token_index"] for p in points]
            ticks = [
                e["prompt"][p["native"][model]["start"] : p["native"][model]["stop"]].replace(
                    "\n", "↵"
                )
                for p in points
            ]
            for c in components:
                ax.scatter(x, [norm(c, p) for p in points], s=15, label=c["id"])
            for p in points:
                if any(tag in ROLES for tag in p["roles"]):
                    ax.axvline(p["native"][model]["token_index"], color="#cccccc", zorder=0)
            ax.set_xticks(x, ticks, rotation=45, ha="right")
            ax.set_title(f"{e['example_id']} · {e['positions'][0]['pool']}", loc="left")
            ax.set_ylabel("Contribution / σ")
        axes[0, 0].legend(loc="upper right", fontsize=8)
        ymax = max(max(ax.get_ylim()[1] for ax in axes[:, 0]), 1e-6)
        for ax in axes[:, 0]:
            ax.set_ylim(-0.01 * ymax, ymax)
        fig.savefig(output / f"token-traces-{model}.png", dpi=130)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "discovery", "confirmation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
