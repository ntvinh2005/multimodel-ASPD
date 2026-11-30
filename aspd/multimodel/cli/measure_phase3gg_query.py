"""Screen active query rank-one candidates at a frozen native routing receiver."""

import argparse
import resource
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_phase3gg_value import read_factor_matrices
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.cli.trace_temporal_month import capture
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm, routing_rows, source_slots

SITES = {"gemma": (0, 16, 4), "granite": (2, 19, 24)}


@torch.inference_mode()
def clean_projection(unit, ids, layer, query, head):
    attn = unit.text_backbone.layers[layer].self_attn
    block = slice(head * attn.head_dim, (head + 1) * attn.head_dim)
    cache = {}

    def observe(_module, args, output):
        cache["input"] = args[0][0, query].float()
        cache["q"] = output[0, query, block].float()

    with ExitStack() as hooks:
        hooks.callback(attn.q_proj.register_forward_hook(observe).remove)
        states, _ = capture(unit, ids, "cuda")
    return cache["input"], cache["q"], states[layer].weights[head, query].float(), block


def difference(p, spans, own, alt):
    return p[..., list(spans[alt])].sum(-1) - p[..., list(spans[own])].sum(-1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "prepared", "joint", "output"):
        p.add_argument(f"--{option}", type=Path, required=True)
    p.add_argument("--model", choices=SITES, required=True)
    args = p.parse_args()
    t0 = time.monotonic()
    prep, prep_sha = sealed(args.prepared)
    joint, joint_sha = sealed(args.joint)
    registry, _, meta = reference(args.config)
    _, ref = read_contract(args.config)
    checkpoint = Path(ref["checkpoint"])
    if (
        prep["split"] != "gg_discovery"
        or joint["preparedSha256"] != prep_sha
        or joint["checkpointSha256"] != meta["checkpointSha256"]
        or sha256_file(checkpoint / "manifest.json") != meta["checkpointSha256"]
    ):
        raise ValueError("requires exact input-identical joint discovery support")
    model = args.model
    owner, layer, head = SITES[model]
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    u, v = read_factor_matrices(checkpoint, owner, model, layer, "q")
    profiles = {
        r["record"]: r for r in jsonl(args.joint / "profiles.jsonl") if "receiver" in r["roles"]
    }
    cases = list(matched_cases(list(jsonl(args.prepared / "cohort.jsonl")), model, "n1", None))
    scores, families = Counter(), {}
    corpus = []
    for index, (family, fmt, _, a, b) in enumerate(cases):
        if index == 4:
            print(
                "two-family benchmark",
                time.monotonic() - t0,
                torch.cuda.max_memory_reserved(),
                flush=True,
            )
        n = a["native"][model]
        query = n["receiver"]
        left, qa, p0, block = clean_projection(unit, n["ids"], layer, query, head)
        right, qb, _, _ = clean_projection(unit, b["native"][model]["ids"], layer, query, head)
        profile = profiles[a["id"]]
        features = [int(i) for i in profile["gates"]["pre"]]
        # Held recipient support on each candidate. Donor gate changes are excluded.
        coeff = v[features] @ (right - left)
        deltas = coeff[:, None] * u[features, block]
        full_q = qb - qa
        projection = (deltas @ full_q / full_q.square().sum().clamp_min(1e-12)).tolist()
        for f, x in zip(features, projection, strict=True):
            scores[f] += x
            families.setdefault(f, set()).add(family)
        corpus.append((family, fmt, a, b, query, p0, profile, features, coeff, deltas, full_q))
    picked = sorted((f for f in scores if len(families[f]) >= 3), key=lambda f: (-scores[f], f))[:3]
    result = []
    for feature in picked:
        for family, fmt, a, b, query, p0, profile, features, coeff, deltas, full_q in corpus:
            spans = source_slots(a, model)
            own, alt = a["source_slot"], b["source_slot"]
            item = {
                "family": family,
                "format": fmt,
                "recipient": a["id"],
                "donor": b["id"],
                "anchor": profile["anchor"],
                "query": query,
                "layer": layer,
                "head": head,
                "bank": "pre",
                "feature": feature,
                "supported": feature in features,
                "resolved": False,
            }
            if feature not in features:
                result.append(item)
                continue
            idx = features.index(feature)
            delta = deltas[idx]
            norm = delta.norm()
            norms = deltas.norm(dim=-1)
            acceptable = (norms >= 0.25 * norm) & (norms > 1e-8)
            acceptable[idx] = False
            eligible = (norms - norm).abs().masked_fill(~acceptable, torch.inf)
            if not acceptable.any() or norm < 1e-8:
                result.append(item)
                continue
            control = int(eligible.argmin())
            peer = deltas[control] * (norm / norms[control])
            rnd = random_norm(delta, 436036 + feature)
            tested = routing_rows(
                unit,
                a["native"][model]["ids"],
                layer,
                head,
                query,
                [None, delta, peer, rnd, full_q],
                use_deltas=True,
            )
            if not torch.equal(tested["route"][0], tested["route"][1]):
                raise ValueError("rank-one query no-op differed")
            p = tested["route"]
            r = difference(p, spans, own, alt)
            signed = [float(x - r[0]) for x in r]
            floor = float((p[0] - p0).abs().sum())
            item.update(
                coefficient_delta=float(coeff[idx]),
                write_norm=float(norm),
                peer_feature=features[control],
                route=signed[2],
                peer=signed[3],
                random=signed[4],
                full_native=signed[5],
                numeric_floor=floor,
                norm_advantage=signed[2] - max(signed[3], signed[4]),
                resolved=abs(signed[2]) > 10 * floor,
            )
            result.append(item)
    summary = {}
    for f in picked:
        all_rows = [r for r in result if r["feature"] == f]
        tested = [r for r in all_rows if "route" in r]
        summary[str(f)] = {
            "eligible_prompt_pairs": len(all_rows),
            "support": sum(r["supported"] for r in all_rows),
            "tested": len(tested),
            "resolved": sum(r["resolved"] for r in tested),
            **{
                k: paired_bootstrap((r["family"], r[k]) for r in tested)
                for k in ("route", "norm_advantage", "full_native")
            },
        }
    args.output.mkdir(exist_ok=False)
    _write_jsonl(args.output / "replays.jsonl", result)
    write_json(
        args.output / "summary.json",
        {
            "model": model,
            "layer": layer,
            "head": head,
            "search_size": len(scores),
            "nomination": "positive family-pooled contribution to native query contrast; at least three active families",
            "candidates": summary,
        },
    )
    seal(
        args.output,
        {
            "split": "gg_discovery",
            "preparedSha256": prep_sha,
            "jointSha256": joint_sha,
            "checkpointSha256": meta["checkpointSha256"],
            "seconds": time.monotonic() - t0,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        ["replays.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
