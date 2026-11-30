"""Nominate discovery-only pairwise groups with the established pooled-reference OT."""

import argparse
from pathlib import Path

import numpy as np

from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.discovery.shared_reference_ot import (
    Distribution,
    complete_partition,
    dissimilarities,
    top_anchors,
    unit_reference,
)
from aspd.multimodel.posthoc.artifacts import write_json

CUTOFF = 0.012002102680746701
COMPONENTS = (
    "gemma.L14.mlp_down/27",
    "gemma.L14.mlp_down/50",
    "gemma.L14.mlp_down/1383",
    "gemma.L15.mlp_gate/1117",
    "gemma.L15.mlp_down/7417",
    "gemma.L16.v/1529",
    "granite.L20.mlp_gate/1117",
    "granite.L20.mlp_down/7417",
    "granite.L22.v/1529",
    "granite.L23.v/4616",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--joint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    joint, digest = sealed(args.joint)
    if joint["split"] != "gg_discovery" or joint["model_order"] != ["gemma", "smol", "granite"]:
        raise ValueError("expected sealed discovery references from the original joint encoder")
    rows = [
        r
        for r in jsonl(args.joint / "profiles.jsonl")
        if any(role.endswith(".value") for role in r["roles"])
    ]
    if len({r["anchor"] for r in rows}) != len(rows):
        raise ValueError("duplicate month anchor")
    arrays = {
        i: dict(np.load(args.joint / f"weights-{i}.npz")) for i in sorted({r["pool"] for r in rows})
    }
    cols = {i: {v: j for j, v in enumerate(a["components"])} for i, a in arrays.items()}
    references = unit_reference(
        np.stack([arrays[r["pool"]]["reference"][r["array_row"]] for r in rows])
    )
    anchor_index = {r["anchor"]: i for i, r in enumerate(rows)}
    audit = {}
    distributions = []
    for component in COMPONENTS:
        strengths = {}
        for r in rows:
            a, col = arrays[r["pool"]], cols[r["pool"]][component]
            strength = float(abs(a["coefficients"][r["array_row"], col]) * a["write_norm"][col])
            if strength > 0:
                strengths[r["anchor"]] = strength
        top = top_anchors(strengths.items(), 8)
        active = [rows[anchor_index[key]] for key in strengths]
        audit[component] = {
            "discovery_prompts": len({r["record"] for r in active}),
            "discovery_families": len({r["family"] for r in active}),
            "anchors": [{"id": a, "contribution_magnitude": w} for a, w in top],
            "confirmation_prompts": None,
        }
        distributions.append(
            Distribution(np.array([anchor_index[a] for a, _ in top]), np.array([w for _, w in top]))
        )
    d = dissimilarities(distributions, references)
    _, groups = complete_partition(d, CUTOFF)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "matching.json",
        {
            "components": COMPONENTS,
            "distances": d.tolist(),
            "discovery_support": audit,
            "cutoff": CUTOFF,
            "complete_linkage_groups": [[COMPONENTS[i] for i in g] for g in groups],
            "qualified_supernodes": [],
            "confirmation_status": "unmeasured; discovery support cannot satisfy confirmation requirements",
            "eligibility": {
                "nonzero_confirmation_prompts_each": 10,
                "confirmation_catalog_mean": 20,
            },
        },
    )
    seal(args.output, {"split": "gg_discovery_ot", "jointSha256": digest}, ["matching.json"])


if __name__ == "__main__":
    main()
