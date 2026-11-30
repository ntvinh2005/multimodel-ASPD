"""Bounded discovery-only test of specialized Gemma L14 Down writes."""

import hashlib
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_temporal_convergence import capture, fraction
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.posthoc.artifacts import write_json
from aspd.multimodel.posthoc.ids import MatrixId
from aspd.multimodel.v3.temporal_format import paired_ci
from aspd.multimodel.v3.temporal_month_corridor import trace_month_corridor
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

DOWN = MatrixId("gemma", 14, "mlp_down")


def declared_cases(rows, gate, ranking, maximum=2):
    """Select preferred/nonpreferred coverage without reading any intervention outcomes."""
    candidates = ranking[:maximum]
    lookup = defaultdict(dict)
    for i, row in enumerate(rows):
        if row["form"] in {"written", "iso"}:
            lookup[row["group"], row["form"]][row["label"]] = i
    result = []
    for (family, _form), idx in sorted(lookup.items()):
        for candidate in [{"feature": 27}, *candidates]:
            feature = candidate["feature"]
            flags = []
            if feature == 27:
                for prefer in (True, False):
                    flags.append(
                        (prefer, sorted(m for m, i in idx.items() if bool(gate[i, 27]) == prefer))
                    )
            else:
                flags = [
                    (True, candidate["joint_preferred_months_without_27"]),
                    (False, candidate["nonpreferred_months"]),
                ]
            for prefer, months in flags:
                available = [m for m in months if not prefer or gate[idx[m], feature]]
                if not available:
                    continue
                # Rotate the selected represented month across the family index.
                j = int(family.rsplit("/", 1)[1])
                m = available[j % len(available)]
                foil = 1 + m % 12
                result.append(
                    (idx[m], idx[foil], feature, "preferred" if prefer else "nonpreferred")
                )
    return result


def causal_followup(model, factors, rows, *, gate, ranking, output, device, importance):
    start = time.monotonic()
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model, key="gemma")
    u, v = factors[DOWN]
    others = [r["feature"] for r in ranking[:2]]
    cases = declared_cases(rows, gate, ranking)
    capture_cache = {}
    completed = []
    eligible = np.asarray(importance[DOWN].beta) > 0.07

    def clean(i):
        if i not in capture_cache:
            capture_cache[i] = capture(unit, rows[i]["models"]["gemma"], 22, 1, device)[0]
        return capture_cache[i]

    for count, (i, fi, feature, stratum) in enumerate(cases):
        row = rows[i]
        raw = row["models"]["gemma"]
        base, foil = clean(i), clean(fi)
        # The original ungated per-case vector is in the existing compressed profile.
        if "down_projection_all" not in row:
            raise ValueError("expected the measured physical Down input readout")
        projections = row["down_projection_all"]
        target = (
            -float(projections[feature]) * u[feature]
            if gate[i, feature]
            else torch.zeros_like(u[feature])
        )
        nz = [j for j in np.flatnonzero(gate[i] & eligible) if j not in {27, *others}]
        size = float(target.norm())
        peer = None
        if nz and size:
            peer = min(
                nz, key=lambda j: (abs(float(u[j].norm()) * abs(float(projections[j])) - size), j)
            )
        peer_edit = (
            -float(projections[peer]) * u[peer] if peer is not None else torch.zeros_like(target)
        )
        peer_edit = size * peer_edit / peer_edit.norm().clamp_min(1e-12)
        seed = int(hashlib.sha256(f"{row['id']}/{feature}".encode()).hexdigest()[:12], 16)
        generator = torch.Generator(device=device).manual_seed(seed)
        random = torch.randn(target.shape, device=device, generator=generator)
        random *= size / random.norm().clamp_min(1e-12)
        other_feature = 27 if feature != 27 else next((j for j in others if gate[i, j]), None)
        both = bool(other_feature is not None and gate[i, other_feature] and gate[i, feature])
        partner = (
            -float(projections[other_feature]) * u[other_feature]
            if both
            else torch.zeros_like(target)
        )
        edits = torch.stack(
            (
                torch.zeros_like(target),
                target,
                peer_edit,
                random,
                partner,
                target + partner,
                target,
                partner,
            )
        )
        names = (
            "identity",
            "remove",
            "learned",
            "random",
            "partner",
            "joint",
            "joint_restore_partner",
            "joint_restore_target",
        )
        trace = trace_month_corridor(model, raw, 22, 1, edits)
        messages = (trace["value"] - trace["value"][0]).transpose(1, 2) @ base["mass"]
        recv = replay_receiver_layer(
            unit,
            raw["ids"],
            22,
            1,
            raw["positions"]["query"],
            list(messages.to(device)),
            device=device,
            use_deltas=True,
        )
        mlp = (recv["mlp_write_before"][1 : len(names) + 1] - recv["mlp_write_before"][0]).cpu()
        floor = (
            float((trace["value"][0] - base["value"]).abs().max())
            * float(base["mass"].sum())
            * (messages.shape[-1] ** 0.5)
        )
        if torch.count_nonzero(messages[0]) or torch.count_nonzero(mlp[0]):
            raise ValueError("B2 no-op parity failed")
        x = (
            foil["message"] * (base["mass"].sum() / foil["mass"].sum().clamp_min(1e-12))
            - base["message"]
        )
        y = foil["mlp_write"] - base["mlp_write"]
        case = {
            "id": row["id"],
            "group": row["group"],
            "form": row["form"],
            "month": row["label"],
            "anchor": row["anchors"]["month_end"],
            "feature": feature,
            "stratum": stratum,
            "active": bool(gate[i, feature]),
            "learned_peer": int(peer) if peer is not None else None,
            "joint_partner": int(other_feature) if both else None,
            "source_token": raw["source"][-1],
            "query_token": raw["positions"]["query"],
            "floor": floor,
            "arms": {
                name: {
                    "message_fraction": fraction(messages[t], x),
                    "mlp_fraction": fraction(mlp[t], y),
                    "message_l2": float(messages[t].norm()),
                    "source_write_l2": float(edits[t].norm()),
                }
                for t, name in enumerate(names)
            },
        }
        completed.append(case)
        if count == 3:
            seconds = (time.monotonic() - start) * len(cases) / (count + 1)
            print(f"B2 causal canary extrapolation {seconds:.1f}s", flush=True)
            if seconds > 7 * 60:
                break
    grouped = defaultdict(list)
    for case in completed:
        if case["active"]:
            grouped[case["feature"], case["form"], case["stratum"]].append(case)
    summaries = {}
    for cell, xs in grouped.items():
        value = {}
        for field in ("message_fraction", "mlp_fraction"):
            blocks = defaultdict(list)
            for case in xs:
                m = case["arms"]
                if m["remove"][field] is None:
                    continue
                blocks["remove"].append((case["group"], m["remove"][field]))
                for ctrl in ("random", "learned"):
                    if ctrl == "learned" and case["learned_peer"] is None:
                        continue
                    if m[ctrl][field] is not None:
                        blocks[f"advantage_{ctrl}"].append(
                            (case["group"], m["remove"][field] - m[ctrl][field])
                        )
            for label, by_case in blocks.items():
                by_family = defaultdict(list)
                for grp, x in by_case:
                    by_family[grp].append(x)
                value[f"{field}/{label}"] = paired_ci([sum(r) / len(r) for r in by_family.values()])
        summaries["/".join(map(str, cell))] = {"cases": len(xs), **value}
    _write_jsonl(output / "causal.jsonl", completed)
    write_json(
        output / "causal_summary.json",
        {
            "planned": len(cases),
            "measured": len(completed),
            "seconds": time.monotonic() - start,
            "results": summaries,
        },
    )
