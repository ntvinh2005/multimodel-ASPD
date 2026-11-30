"""Apply the existing pooled-reference Semantic OT to GG2 causal candidates."""

import argparse
from collections import defaultdict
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
KNOWN = (
    "gemma.L15.mlp_down/7417",
    "gemma.L16.v/1529",
    "granite.L20.mlp_down/7417",
    "granite.L22.v/1529",
)


def catalog(joint, raw):
    manifest, digest = sealed(joint)
    if manifest["model_order"] != ["gemma", "smol", "granite"]:
        raise ValueError("invalid shared reference")
    profiles = list(jsonl(joint / "profiles.jsonl"))
    index = {r["anchor"]: i for i, r in enumerate(profiles)}
    arrays = {i: dict(np.load(joint / f"weights-{i}.npz")) for i in {r["pool"] for r in profiles}}
    cols = {i: {key: j for j, key in enumerate(a["components"])} for i, a in arrays.items()}
    supports = defaultdict(dict)
    for r in profiles:
        if not any(k.endswith(".value") for k in r["roles"]):
            continue
        i, j = r["pool"], r["array_row"]
        for key in KNOWN:
            c = cols[i][key]
            weight = float(abs(arrays[i]["coefficients"][j, c]) * arrays[i]["write_norm"][c])
            if weight > 0:
                supports[key][r["anchor"]] = weight
    for source in raw:
        m, _ = sealed(source)
        if m["jointSha256"] != digest:
            raise ValueError("rank-one support must use identical pooled references")
        for r in jsonl(source / "records.jsonl"):
            if "o_clean_coefficient" not in r or not r["selected"]:
                continue
            key = f"{m['model']}.L{r['layer']:02d}.o/{r['o_id']}"
            w = abs(r["o_clean_coefficient"]) * r["o_write_factor_norm"]
            if w > 0:
                supports[key][r["receiver_anchor"]] = w
    counts = {
        key: {
            "prompts": len({profiles[index[a]]["record"] for a in v}),
            "families": len({profiles[index[a]]["family"] for a in v}),
        }
        for key, v in supports.items()
    }
    ref = unit_reference(
        np.stack([arrays[r["pool"]]["reference"][r["array_row"]] for r in profiles])
    )
    return supports, counts, index, ref, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("joint", "output", "confirmation-joint"):
        p.add_argument(f"--{k}", type=Path, required=k != "confirmation-joint")
    p.add_argument("--discovery", type=Path, nargs="+", required=True)
    p.add_argument("--confirmation", type=Path, nargs="*", default=[])
    args = p.parse_args()
    supports, counts, index, reference, jid = catalog(args.joint, args.discovery)
    keys = sorted(supports)
    distribution = [
        Distribution(np.array([index[a] for a, _ in top]), np.array([w for _, w in top]))
        for key in keys
        if (top := top_anchors(supports[key].items(), 8))
    ]
    distances = dissimilarities(distribution, reference)
    _, groups = complete_partition(distances, CUTOFF)
    checked = {}
    confirm_jid = None
    if args.confirmation_joint is not None:
        _, checked, _, _, confirm_jid = catalog(args.confirmation_joint, args.confirmation)
    args.output.mkdir(exist_ok=False)
    write_json(
        args.output / "matching.json",
        {
            "keys": keys,
            "candidate_groups": [[keys[i] for i in g] for g in groups],
            "pair_distances": distances.tolist(),
            "cutoff": CUTOFF,
            "discovery_support": counts,
            "confirmation_support": {key: checked.get(key) for key in keys},
            "coverage_scope": "O support is a lower bound from measured selected sender-active cases",
            "qualification_rule": {
                "min_confirmation_prompts": 10,
                "min_confirmation_catalog_mean": 20,
            },
            "verified_supernodes": [],
        },
    )
    seal(
        args.output, {"discovery_joint": jid, "confirmation_joint": confirm_jid}, ["matching.json"]
    )


if __name__ == "__main__":
    main()
