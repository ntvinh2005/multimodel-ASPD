"""Bounded discovery and independent testing of specialized Gemma L14 Down writes."""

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

# Selected from the discovery cohort before measuring any fresh examples.
FROZEN = (
    {
        "feature": 50,
        "joint_preferred_months_without_27": [1, 2],
        "nonpreferred_months": [3, 5, 9, 10],
    },
    {
        "feature": 1383,
        "joint_preferred_months_without_27": [4],
        "nonpreferred_months": [1, 2, 5, 9, 10],
    },
)
FROZEN_PEERS = {
    (50, "written", 1): (7417,),
    (50, "written", 2): (7417,),
    (50, "iso", 1): (4259,),
    (50, "iso", 2): (7983, 1657),
    (1383, "written", 4): (7417, 1117),
    (1383, "iso", 4): (1657,),
}
MIN_FAMILIES = 12
FLOOR_MULTIPLIER = 10
MIN_RESOLVED_FRACTION = 0.90


def freeze_manifest():
    return {
        "candidates": list(FROZEN),
        "preferred_peers": {"/".join(map(str, key)): list(v) for key, v in FROZEN_PEERS.items()},
        "minimum_matched_families_each_candidate_format": MIN_FAMILIES,
        "minimum_positive_control_contrasts": 6,
        "minimum_resolved_fraction": MIN_RESOLVED_FRACTION,
        "floor_multiplier": FLOOR_MULTIPLIER,
        "predefined_target": "remove rank-one write; signed change toward clean next-month donor",
        "precision": "removal and paired removal-minus-control vectors at both recipient levels",
        "restoration": "restore clean L22 source-span V in the native fixed-routing receiver",
    }


def declared_cases(rows, gate, ranking, maximum=2, *, frozen=False):
    """Select preferred/nonpreferred coverage without reading any intervention outcomes."""
    candidates = ranking[:maximum]
    lookup = defaultdict(dict)
    for i, row in enumerate(rows):
        if row["form"] in {"written", "iso"}:
            lookup[row["group"], row["form"]][row["label"]] = i
    result = []
    for (family, _form), idx in sorted(lookup.items()):
        for candidate in candidates if frozen else [{"feature": 27}, *candidates]:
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
                available = [m for m in months if m in idx and 1 + m % 12 in idx]
                if prefer and not frozen:
                    available = [m for m in available if gate[idx[m], feature]]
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


def causal_followup(
    model, factors, rows, *, gate, ranking, output, device, importance, frozen=False
):
    start = time.monotonic()
    unit = SimpleNamespace(forward_model=model, text_backbone=model.model, key="gemma")
    u, v = factors[DOWN]
    others = [r["feature"] for r in ranking[:2]]
    cases = declared_cases(rows, gate, ranking, frozen=frozen)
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
        if frozen and stratum == "preferred":
            peer_ids = FROZEN_PEERS[feature, row["form"], row["label"]]
        else:
            peer_ids = np.flatnonzero(gate[i] & eligible)
        nz = [j for j in peer_ids if gate[i, j] and eligible[j] and j not in {27, *others}]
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
        value = trace["value"]
        if frozen:
            # Clone the intervened row, then replace the complete measured source-span
            # V values at the declared fixed-routing receiver with their clean values.
            restore = value[1].clone()
            restore[:] = value[0]
            value = torch.cat((value, restore[None]))
            edits = torch.cat((edits, target[None]))
            names += ("restore_late_v",)
        messages = (value - value[0]).transpose(1, 2) @ base["mass"]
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
        mlp_floor = float((recv["mlp_write_before"][0].cpu() - base["mlp_write"]).norm())
        if frozen and (torch.count_nonzero(messages[-1]) or torch.count_nonzero(mlp[-1])):
            raise ValueError("B2 late clean V restoration failed")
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
            "mlp_floor": mlp_floor,
            "control_contrast_l2": {
                name: {
                    "message": float((messages[1] - messages[j]).norm()),
                    "mlp": float((mlp[1] - mlp[j]).norm()),
                }
                for j, name in [(2, "learned"), (3, "random")]
            },
            "arms": {
                name: {
                    "message_fraction": fraction(messages[t], x),
                    "mlp_fraction": fraction(mlp[t], y),
                    "message_l2": float(messages[t].norm()),
                    "mlp_l2": float(mlp[t].norm()),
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
    if frozen:
        qualification = qualify(completed)
    else:
        qualification = None
    _write_jsonl(output / "causal.jsonl", completed)
    write_json(
        output / "causal_summary.json",
        {
            "planned": len(cases),
            "measured": len(completed),
            "seconds": time.monotonic() - start,
            "results": summaries,
            "frozen_confirmation": qualification,
        },
    )


def qualify(rows):
    """Require matched preferred-family confidence intervals and measured precision."""
    results = {}
    for feature in (50, 1383):
        for form in ("written", "iso"):
            cases = [
                r
                for r in rows
                if r["feature"] == feature and r["form"] == form and r["stratum"] == "preferred"
            ]
            matched = [
                r
                for r in cases
                if r["active"]
                and r["learned_peer"] is not None
                and all(
                    r["arms"][a][f] is not None
                    for a in ("remove", "learned", "random")
                    for f in ("message_fraction", "mlp_fraction")
                )
            ]
            signed = {}
            resolved = {}
            for level, floor_key in (("message", "floor"), ("mlp", "mlp_floor")):
                for comparator in ("identity", "learned", "random"):
                    by_family = defaultdict(list)
                    family_resolved = defaultdict(list)
                    field = f"{level}_fraction"
                    for r in matched:
                        v = r["arms"]["remove"][field] - r["arms"][comparator][field]
                        by_family[r["group"]].append(v)
                        norm = (
                            r["arms"]["remove"][f"{level}_l2"]
                            if comparator == "identity"
                            else r["control_contrast_l2"][comparator][level]
                        )
                        family_resolved[r["group"]].append(norm > FLOOR_MULTIPLIER * r[floor_key])
                    key = f"{level}/{comparator}"
                    signed[key] = paired_ci([sum(v) / len(v) for v in by_family.values()])
                    resolved[key] = sum(all(v) for v in family_resolved.values())
            n = len({r["group"] for r in matched})
            results[f"{feature}/{form}"] = {
                "planned_families": len({r["group"] for r in cases}),
                "active_families": len({r["group"] for r in cases if r["active"]}),
                "matched_families": n,
                "signed_fraction_ci": signed,
                "resolved_families": resolved,
                "qualifies": n >= MIN_FAMILIES
                and all(r["ci95"] is not None and r["ci95"][0] > 0 for r in signed.values())
                and all(k >= MIN_RESOLVED_FRACTION * n for k in resolved.values()),
            }
    return results
