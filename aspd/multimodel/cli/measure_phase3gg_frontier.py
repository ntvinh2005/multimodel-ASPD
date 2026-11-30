"""Screen and intervene on query-message parents and source keys."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.evaluate_phase3n_temporal import reference
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.v3 import phase3gg_frontier as f
from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.models import load_frozen_v3_model
from aspd.multimodel.v3.phase3n_native import matched_cases
from aspd.multimodel.v3.phase31b_native import random_norm, routing_rows, source_slots


def choose_sites(nom):
    ordered = json.loads((nom / "nominations.json").read_text())
    late = next((s for s in ordered if "historical" in s["nominations"]), None)
    early = next((s for s in ordered if "top_covered" in s["nominations"]), None)
    if late is None or early is None or early["layer"] >= late["layer"]:
        raise ValueError("candidate pair does not define an ordered frontier")
    return ((early["layer"], early["head"]), (late["layer"], late["head"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "registration", "native-run", "output"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--model", choices=("gemma", "granite"), required=True)
    p.add_argument("--frontier-lock", type=Path)
    args = p.parse_args()
    begun = time.monotonic()
    registration, rsha = sealed(args.registration)
    prep, psha = sealed(args.prepared)
    nom, nsha = sealed(args.native_run)
    lock, lock_sha = sealed(args.frontier_lock) if args.frontier_lock else (None, None)
    expected_split = "gg_confirmation" if lock else "gg_discovery"
    if (
        registration["split"] != "gg_admission"
        or prep["split"] != expected_split
        or prep["freezeSha256"] != rsha
        or nom["model"] != args.model
        or (not lock and nom["preparedSha256"] != psha)
        or nom["benchmark"]
        or nom["split"] != "discovery"
        or nom["behaviorSha256"] != rsha
    ):
        raise ValueError("requires registered pairwise native discovery")
    model = args.model
    if lock and (
        lock["split"] != "gg_frontier_lock"
        or lock["confirmationSha256"] != psha
        or lock["nativeNominations"][model] != nsha
        or lock["registrationSha256"] != rsha
    ):
        raise ValueError("frontier confirmation requires frozen parents and matching input")
    early, late = choose_sites(args.native_run)
    registry, toks, meta = reference(args.config)
    unit = load_frozen_v3_model(registry[model], "cuda", local_files_only=True)
    unit.forward_model.config._attn_implementation = "eager"
    raw = list(jsonl(args.prepared / "cohort.jsonl"))
    cases = list(matched_cases(raw, model, "n1", None))
    scores = defaultdict(list)
    nom_items = []
    if lock:
        frozen_parents = [tuple(parent) for parent in lock["parents"][model]]
    else:
        for family, fmt, _axis, a, b in cases:
            n = a["native"][model]
            q = n["receiver"]
            pair = f.paired_capture(unit, a, b, model)
            (left, qa), (right, qb) = pair
            _, sl = f.late_attention(unit, early)
            natural = qb[early[0]][sl].float() - qa[early[0]][sl].float()
            g = f.q_gradient(unit, n["ids"], early, q, natural / natural.norm().clamp_min(1e-8))
            for layer, head, s, _ in f.entity_candidates(left, right, a, b, model, q, g):
                scores[layer, head].append((family, s))
                nom_items.append(
                    {
                        "family": family,
                        "format": fmt,
                        "recipient": a["id"],
                        "layer": layer,
                        "head": head,
                        "Q_direction_gradient_dot_entity_message": s,
                    }
                )
        peak = sorted(((paired_bootstrap(v)["mean"], k) for k, v in scores.items()), reverse=True)[
            :3
        ]
        frozen_parents = [tuple(k) for _, k in peak]
    print("early", early, "late", late, "entity candidates", frozen_parents, flush=True)
    rows = []
    for family, fmt, _axis, a, b in cases:
        n = a["native"][model]
        q = n["receiver"]
        pair = f.paired_capture(unit, a, b, model)
        (left, qa), (right, qb) = pair
        slots = source_slots(a, model)
        own, alt = a["source_slot"], b["source_slot"]
        month = [n["answers"][a["options"].index(r["answer"])][0] for r in (a, b)]
        _, sl = f.late_attention(unit, early)
        zeros = [torch.zeros_like(left[ly].head_output[q]).flatten() for ly in range(early[0])]
        messages = {
            (layer, h): m
            for layer, h, _, m in f.entity_candidates(left, right, a, b, model, q, zeros)
        }
        trials = [("early_to_late", early, late, f.early_message(unit, a, b, model, early, pair))]
        trials.extend(
            ("entity_to_early", site, early, messages[site])
            for site in frozen_parents
            if site in messages
        )
        for label, parent, reader, delta in trials:
            dq, p, m = f.parent_to_reader(
                unit,
                n["ids"],
                parent,
                reader,
                q,
                delta,
                random_norm(delta, 19339 + parent[0] * 113 + parent[1]),
                slots,
                month,
            )
            d = dq[2] - dq[0]
            _, sl = f.late_attention(unit, reader)
            natural = qb[reader[0]][sl].float() - qa[reader[0]][sl].float()
            natural_projection = float(d @ natural / natural.square().sum().clamp_min(1e-12))
            route = p[:, list(slots[alt])].sum(-1) - p[:, list(slots[own])].sum(-1)
            isolated = routing_rows(unit, n["ids"], *reader, q, [None, d], use_deltas=True)["route"]
            is_delta = isolated[2] - isolated[0]
            isolation_effect = float(
                is_delta[list(slots[alt])].sum() - is_delta[list(slots[own])].sum()
            )
            rows.append(
                {
                    "kind": label,
                    "family": family,
                    "format": fmt,
                    "recipient": a["id"],
                    "donor": b["id"],
                    "query": q,
                    "entity_token_span": n["spans"]["query.entity"]["indices"],
                    "anchors": a["shared_source_text_anchors"],
                    "parent": parent,
                    "reader": reader,
                    "parent_O_input_l2": float(delta.norm()),
                    "Q_alternate_fraction": natural_projection,
                    "route_total": float(route[2] - route[0]),
                    "route_restored": float(route[3] - route[0]),
                    "route_isolated_Q": isolation_effect,
                    "route_norm": float(route[4] - route[0]),
                    "output_total": float(m[2] - m[0]),
                    "output_restored": float(m[3] - m[0]),
                }
            )
        for site in (early, late):
            r = f.key_measure(unit, a, model, toks[model], site)
            if r is not None:
                rows.append(
                    {
                        "kind": "source_key",
                        "family": family,
                        "format": fmt,
                        "recipient": a["id"],
                        "query": q,
                        "anchors": a["shared_source_text_anchors"],
                        "reader": site,
                        **r,
                    }
                )
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["kind"], tuple(r.get("parent", ())), tuple(r["reader"])].append(r)
    summary = []
    for (kind, parent, reader), group in grouped.items():
        keys = (
            ("route_shift", "norm_route", "output_margin", "norm_margin")
            if kind == "source_key"
            else (
                "Q_alternate_fraction",
                "route_total",
                "route_restored",
                "route_isolated_Q",
                "route_norm",
                "output_total",
                "output_restored",
            )
        )
        comparisons = {k: paired_bootstrap((r["family"], r[k]) for r in group) for k in keys}
        if kind != "source_key":
            comparisons["mediation"] = paired_bootstrap(
                (r["family"], r["route_total"] - r["route_restored"]) for r in group
            )
            comparisons["advantage_norm"] = paired_bootstrap(
                (r["family"], r["route_total"] - r["route_norm"]) for r in group
            )
        else:
            comparisons["advantage_norm"] = paired_bootstrap(
                (r["family"], r["route_shift"] - r["norm_route"]) for r in group
            )
        summary.append(
            {
                "kind": kind,
                "parent": parent,
                "reader": reader,
                "n": len(group),
                "measures": comparisons,
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    _write_jsonl(args.output / "attribution.jsonl", nom_items)
    _write_jsonl(args.output / "edges.jsonl", rows)
    write_json(args.output / "summary.json", summary)
    seal(
        args.output,
        {
            "model": model,
            "split": expected_split,
            "frontierLockSha256": lock_sha,
            "preparedSha256": psha,
            "nativeNominationSha256": nsha,
            "checkpointSha256": meta["checkpointSha256"],
            "registeredSha256": rsha,
            "seconds": time.monotonic() - begun,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        ["attribution.jsonl", "edges.jsonl", "summary.json"],
    )


if __name__ == "__main__":
    main()
