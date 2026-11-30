"""Natural temporal routing and isolated value-message factorial."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import torch

from aspd.multimodel.v3.deep_temporal import contrast_projection, paired_bootstrap
from aspd.multimodel.v3.phase3n_temporal import MONTHS, PRIMARY_FORMATS
from aspd.multimodel.v3.phase31b_native import (
    continuation_margins,
    native_capture,
    random_norm,
    routing_rows,
    source_slots,
)
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer


def matched_cases(rows, model, task, limit):
    ordered = sorted({r["family"] for r in rows})[:limit]
    groups = defaultdict(list)
    for r in rows:
        if (
            r["variant"] == "core"
            and r["task"] == task
            and r["format"] in PRIMARY_FORMATS
            and r["common_single"]
            and r["family"] in ordered
        ):
            groups[r["family"], r["format"]].append(r)
    for (family, fmt), block in sorted(groups.items()):
        selected = {}
        for a, b in combinations(block, 2):
            axis = tuple(k for k in ("entity", "event") if a[k] != b[k])
            if len(axis) != 1:
                continue
            x, y = a["native"][model], b["native"][model]
            if (
                x["receiver"] != y["receiver"]
                or x["source_prefix"] != y["source_prefix"]
                or x["ids"][: x["source_prefix"] + 1] != y["ids"][: y["source_prefix"] + 1]
            ):
                continue
            if int(family.rsplit("-", 1)[1]) % 2:
                a, b = b, a
            selected.setdefault(axis[0], (family, fmt, axis[0], a, b))
        yield from selected.values()


def changed_month(row, slot, model, tok, month):
    old = row["native"][model]["ids"]
    start, stop = row["spans"][f"source.{slot}.value"]
    prompt = row["prompt"][:start] + month + row["prompt"][stop:]
    new = tok(prompt, add_special_tokens=True)["input_ids"]
    if len(old) != len(new):
        return None
    diff = {j for j, (a, b) in enumerate(zip(old, new, strict=True)) if a != b}
    anchor = row["native"][model]["spans"][f"source.{slot}.value"]["indices"]
    return new if diff and diff <= set(anchor) else None


def paraphrase(row, model, tok):
    source = len(row["context"]) + 2
    tail = row["prompt"][source:]
    for a, b in (
        ("month on ", "month for "),
        ("dated in ", "dated during "),
        ("month of", "month of"),
    ):
        if a not in tail or a == b:
            continue
        x = tok(row["prompt"][:source] + tail.replace(a, b, 1), add_special_tokens=True)[
            "input_ids"
        ]
        old = row["native"][model]["ids"]
        if (
            len(old) == len(x)
            and old != x
            and x[: row["native"][model]["source_prefix"] + 1]
            == old[: row["native"][model]["source_prefix"] + 1]
        ):
            return x
    return None


def factorial(rows, selected_delta, alternate_delta, selected_span, alternate_span):
    """Use identical native V deltas with clean and dynamically recomputed Q weights."""
    p = rows["route"]
    clean = p[0]
    switched = p[2]
    baseline = rows["message"][0]
    droute = rows["message"][2] - baseline
    own = clean[list(selected_span)] @ selected_delta
    other = clean[list(alternate_span)] @ alternate_delta
    joint = droute + switched[list(alternate_span)] @ alternate_delta
    return {
        "routing": droute,
        "selected_v": own,
        "alternate_v": other,
        "joint": joint,
        "interaction": joint - droute - other,
    }


def _direction(value, ref):
    return contrast_projection(
        value.float().cpu().numpy(),
        torch.zeros_like(value).float().cpu().numpy(),
        ref.float().cpu().numpy(),
        noise_floor=0,
    )


@torch.inference_mode()
def test_site(unit, model, tok, a, b, release, states, options_at):
    layer, head = release["layer"], release["head"]
    native = a["native"][model]
    qpos = native["receiver"]
    left, right, qa, qb = states
    width = left[layer].head_output.shape[-1]
    block = slice(head * width, (head + 1) * width)
    full_delta = (qb[layer].float() - qa[layer].float()).reshape(-1, width)
    change = full_delta[head]
    other_heads = [idx for idx in range(len(full_delta)) if idx != head]
    peer = min(other_heads, key=lambda h: abs(float(full_delta[h].norm() - change.norm())))
    peer_d = full_delta[peer] * (change.norm() / full_delta[peer].norm().clamp_min(1e-12))
    controls = [None, change, peer_d, random_norm(change, 1507 + layer * 113 + head)]
    same_answer = paraphrase(a, model, tok)
    if same_answer:
        _, qlex = native_capture(unit, same_answer)
        lex_delta = qlex[layer][block].float() - qa[layer][block].float()
        controls.append(lex_delta * (change.norm() / lex_delta.norm().clamp_min(1e-12)))
    clean = left[layer].head_output[qpos, head].float()
    routed = routing_rows(unit, native["ids"], layer, head, qpos, controls, use_deltas=True)
    if not torch.equal(routed["route"][0], routed["route"][1]) or not torch.equal(
        routed["message"][0], routed["message"][1]
    ):
        raise ValueError("same-batch identity moved a clean native receiver")
    p0 = routed["route"][0]
    native_p = left[layer].weights[head, qpos].float()
    floor_head = float((routed["message"][0] - clean).norm())
    floor_route = float((p0 - native_p).abs().sum())
    slots = source_slots(a, model)
    own, other = a["source_slot"], b["source_slot"]

    def direction(p):
        return float(p[list(slots[other])].sum() - p[list(slots[own])].sum())

    route_delta = [direction(p) - direction(p0) for p in routed["route"]]
    names = ["identity", "route", "route_peer", "route_random"]
    delta = list(routed["message"][1:] - routed["message"][0])
    if same_answer:
        names.append("route_lexical")
    frame = {
        "route_difference": route_delta[2],
        "route_peer": route_delta[3],
        "route_random": route_delta[4],
        "route_lexical": route_delta[5] if same_answer else None,
        "query_delta_l2": float(change.norm()),
        "peer_head": peer,
        "floor_route_l1": floor_route,
        "floor_head_l2": floor_head,
        "no_op_route": route_delta[1],
    }
    # Insert an unseen month at either source independently. Other source tokens stay exact.
    start_seed = (int(a["family"].rsplit("-", 1)[1])) % len(MONTHS)
    replacement = None
    for j in range(len(MONTHS)):
        month = MONTHS[(start_seed + j) % len(MONTHS)]
        if month in a["options"]:
            continue
        edited = [changed_month(a, slot, model, tok, month) for slot in (own, other)]
        if all(edited):
            replacement = (month, edited)
            break
    saved_content = None
    if replacement is not None:
        month, edit_ids = replacement
        kv = head // (left[layer].weights.shape[0] // left[layer].values.shape[0])
        values = []
        snapshots = []
        for slot, ids in zip((own, other), edit_ids, strict=True):
            changed, _ = native_capture(unit, ids)
            idx = list(slots[slot])
            values.append(
                changed[layer].values[kv, idx].float() - left[layer].values[kv, idx].float()
            )
            snapshots.append(changed[layer].head_output[qpos, head].float() - clean)
        arm = factorial(routed, *values, slots[own], slots[other])
        names += ["selected_v", "alternate_v", "joint", "v_irrelevant_norm", "v_random_norm"]
        irrelevant = arm["alternate_v"]
        selected = arm["selected_v"]
        normalized = irrelevant * (selected.norm() / irrelevant.norm().clamp_min(1e-12))
        content_indices = list(range(len(delta), len(delta) + 5))
        delta += [
            selected,
            irrelevant,
            arm["joint"],
            normalized,
            random_norm(selected, 33093 + layer * 113 + head),
        ]
        saved_content = {
            "replacement": month,
            "interaction_l2": float(arm["interaction"].norm()),
            "selected_axis": _direction(selected, snapshots[0]),
            "selected_v_minus_irrelevant_l2": float(selected.norm() - irrelevant.norm()),
            "restored_routing_arm": "alternate_v",
            "restored_content_arm": "route",
        }
    replay = replay_receiver_layer(
        unit, native["ids"], layer, head, qpos, delta, device="cuda", use_deltas=True
    )
    clean_mlp = replay["mlp_write_before"][0]
    count = len(delta)
    restored = replay["mlp_write_after"][1 + count :]
    if not torch.equal(restored, clean_mlp.expand_as(restored)) or not torch.equal(
        replay["mlp_write_before"][1], clean_mlp
    ):
        raise ValueError("native local MLP identity or restoration failed")
    raw = []
    for i, (name, d) in enumerate(zip(names, delta, strict=True), 1):
        raw.append(
            (
                name,
                {
                    "head_l2": float(d.norm()),
                    "mlp_l2": float((replay["mlp_write_before"][i] - clean_mlp).norm()),
                    "mlp_restoration_l2": float(
                        (replay["layer_write"][i] - replay["layer_write"][i + count]).norm()
                    ),
                },
            )
        )
    effects = dict(raw)
    correct = native["answers"][a["options"].index(a["answer"])]
    alternate = native["answers"][a["options"].index(b["answer"])]
    scores = continuation_margins(unit, native["ids"], layer, head, qpos, delta, alternate, correct)
    for i, name in enumerate(names, 1):
        effects[name]["output_route_margin_change"] = scores[i] - scores[0]
    if saved_content:
        replacement_token = options_at(tok, a["prompt"], [saved_content["replacement"]])["answers"][
            0
        ]
        content_delta = [delta[0], *(delta[j] for j in content_indices)]
        read = continuation_margins(
            unit, native["ids"], layer, head, qpos, content_delta, replacement_token, correct
        )
        for j, i in enumerate(content_indices, 2):
            effects[names[i]]["output_content_margin_change"] = read[j] - read[0]
        saved_content["output_no_op"] = read[1] - read[0]
    return {
        **frame,
        **release,
        "content": saved_content,
        "arms": effects,
        "no_op_output": scores[1] - scores[0],
        "clean_correct_minus_alternate": -scores[0],
        "recipient": a["id"],
        "donor": b["id"],
        "query_index": qpos,
        "source_anchors": a["shared_source_text_anchors"],
        "source_slots": slots,
        "selected_slot": own,
        "alternate_slot": other,
        "source_mass": {
            name: [float(p[list(s)].sum()) for s in slots]
            for name, p in zip(
                ("clean", "identity", "query", "peer", "norm", "lexical"),
                routed["route"],
                strict=False,
            )
        },
        "native_projection": _direction(
            delta[1], right[layer].head_output[qpos, head].float() - clean
        ),
    }


def aggregate(rows):
    sites = defaultdict(list)
    for r in rows:
        sites[r["axis"], r["layer"], r["head"]].append(r)
    results = []
    for (axis, layer, head), group in sorted(sites.items()):
        readouts = {
            "route": lambda r: r["route_difference"],
            "route_peer_advantage": lambda r: r["route_difference"] - r["route_peer"],
            "route_random_advantage": lambda r: r["route_difference"] - r["route_random"],
            "route_lexical_advantage": lambda r: (
                r["route_difference"] - r["route_lexical"]
                if r["route_lexical"] is not None
                else None
            ),
            "route_output": lambda r: r["arms"]["route"]["output_route_margin_change"],
            "selected_v_output": lambda r: (
                r["arms"]["selected_v"]["output_content_margin_change"] if r["content"] else None
            ),
            "v_control_advantage": lambda r: (
                r["arms"]["selected_v"]["output_content_margin_change"]
                - r["arms"]["v_irrelevant_norm"]["output_content_margin_change"]
                if r["content"]
                else None
            ),
            "v_norm_advantage": lambda r: (
                r["arms"]["selected_v"]["output_content_margin_change"]
                - r["arms"]["v_random_norm"]["output_content_margin_change"]
                if r["content"]
                else None
            ),
            "joint_vs_clean_routing_content": lambda r: (
                r["arms"]["joint"]["output_content_margin_change"]
                - r["arms"]["alternate_v"]["output_content_margin_change"]
                if r["content"]
                else None
            ),
        }
        summaries = {}
        for key, calc in readouts.items():
            obs = [(r["family"], v) for r in group if (v := calc(r)) is not None]
            summaries[key] = paired_bootstrap(obs)
        results.append(
            {
                "axis": axis,
                "layer": layer,
                "head": head,
                "cases": len(group),
                "resolved_route": sum(
                    abs(r["route_difference"]) > 10 * r["floor_route_l1"] for r in group
                ),
                "readouts": summaries,
            }
        )
    return results
