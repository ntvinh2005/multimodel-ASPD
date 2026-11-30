"""Receiver-local native routing and clean-routing content diagnostics."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from datetime import date
from itertools import combinations

import torch

from aspd.multimodel.cli.trace_temporal_month import capture
from aspd.multimodel.v3.deep_temporal import contrast_projection, paired_bootstrap
from aspd.multimodel.v3.phase31b_temporal import render_date
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer


def pairs(rows, model, tasks, family_limit=None):
    allowed = sorted({r["family"] for r in rows})[:family_limit]
    groups = defaultdict(list)
    for r in rows:
        if r["variant"] == "core" and r["task"] in tasks and r["family"] in allowed:
            groups[r["family"], r["task"], r["format"]].append(r)
    selected = {}
    for (family, task, fmt), group in sorted(groups.items()):
        for a, b in combinations(group, 2):
            axis = tuple(v for v in ("entity", "event") if a[v] != b[v])
            if len(axis) != 1:
                continue
            left, right = a["native"][model], b["native"][model]
            x, y = left["spans"]["completed_source"], right["spans"]["completed_source"]
            x_end, y_end = x["indices"][-1] + 1, y["indices"][-1] + 1
            if (
                not x["exact_end"]
                or not y["exact_end"]
                or len(left["ids"]) != len(right["ids"])
                or left["ids"][:x_end] != right["ids"][:y_end]
            ):
                continue
            for first, second in ((a, b), (b, a)):
                key = family, task, axis[0], fmt
                if key not in selected:
                    direction = (int(family.rsplit("-", 1)[1]) + sum(map(ord, fmt))) % 2
                    selected[key] = (first, second) if direction == 0 else (second, first)
    return [(key, *v) for key, v in selected.items()]


@torch.inference_mode()
def native_capture(unit, ids):
    q = {}
    with ExitStack() as stack:
        for i, block in enumerate(unit.text_backbone.layers):
            proj = block.self_attn.q_proj

            def read(_m, _x, y, *, layer=i):
                q[layer] = y[0, -1].detach().clone()

            stack.callback(proj.register_forward_hook(read).remove)
        trace, _ = capture(unit, ids, "cuda")
    return trace, q


def source_slots(row, model):
    native = row["native"][model]
    return [
        tuple(native["spans"][f"source.{i}.date"]["indices"]) for i in range(len(row["records"]))
    ]


def rank_observation(left, right, a, b, model):
    old, new = a["source_slot"], b["source_slot"]
    spans = source_slots(a, model)
    query = a["native"][model]["receiver"]
    for layer, ra in left.items():
        rb = right[layer]
        pre = ra.weights[:, query, list(spans[new])].float().sum(-1) - ra.weights[
            :, query, list(spans[old])
        ].float().sum(-1)
        post = rb.weights[:, query, list(spans[new])].float().sum(-1) - rb.weights[
            :, query, list(spans[old])
        ].float().sum(-1)
        self_mass = ra.weights[:, query, list(spans[old])].float().sum(-1)
        for head, (effect, weight) in enumerate(
            zip((post - pre).tolist(), self_mass.tolist(), strict=True)
        ):
            yield layer, head, effect, weight


def nominate(observations, covered, historical):
    groups = defaultdict(list)
    for r in observations:
        groups[r["task"], r["axis"], r["layer"], r["head"]].append(r)
    modes = defaultdict(list)
    for (task, axis, layer, head), rows in groups.items():
        directions = defaultdict(list)
        for row in rows:
            directions[row["family"]].append(row["routing_observation"])
        mean = sum(sum(v) / len(v) for v in directions.values()) / len(directions)
        modes[(task, axis)].append(
            {"task": task, "axis": axis, "layer": layer, "head": head, "rank_mean": mean}
        )
    output = []
    for items in modes.values():
        order = sorted(items, key=lambda r: (-r["rank_mean"], r["layer"], r["head"]))
        overall = order[0]
        asourced = next((item for item in order if item["layer"] in covered), None)
        hist = next((item for item in order if (item["layer"], item["head"]) == historical), None)
        chosen = {}
        for label, item in (
            ("top_routing", overall),
            ("top_covered", asourced),
            ("historical", hist),
        ):
            if item is not None:
                key = item["layer"], item["head"]
                if key in chosen:
                    chosen[key]["nominations"].append(label)
                else:
                    chosen[key] = {**item, "nominations": [label]}
        output.extend(chosen.values())
    return output


@torch.inference_mode()
def routing_rows(unit, ids, layer, head, position, q_rows, *, device="cuda", use_deltas=False):
    """Measure one head/query, letting the native attention execute its own RoPE and masks."""
    block = unit.text_backbone.layers[layer]
    attention = block.self_attn
    width = attention.head_dim
    begin = width * head
    collected = {}
    count = len(q_rows) + 1

    def replace(_mod, _inputs, output):
        result = output.clone()
        for i, value in enumerate(q_rows, 1):
            if value is None:
                continue
            slot = result[i, position, begin : begin + width]
            slot.copy_(slot.float() + value if use_deltas else value)
        outside = result.clone()
        outside[1:, position, begin : begin + width] = output[1:, position, begin : begin + width]
        if not torch.equal(outside, output):
            raise ValueError("Q edit changed another physical receiver")
        collected["q"] = output[0, position, begin : begin + width].clone()
        return result

    def values(_mod, _arg, y):
        if not torch.equal(y, y[:1].expand_as(y)):
            raise ValueError("routing intervention changed source V")
        collected["v"] = y[0].detach()

    def keys(_mod, _arg, y):
        if not torch.equal(y, y[:1].expand_as(y)):
            raise ValueError("routing intervention changed source K")

    def head_input(_mod, args):
        whole = args[0]
        residual = whole.clone()
        residual[:, position, begin : begin + width] = whole[0, position, begin : begin + width]
        if not torch.equal(residual, residual[:1].expand_as(residual)):
            raise ValueError("routing edit changed unrelated message inputs")
        collected["message"] = whole[:, position, begin : begin + width].float()

    def weights(_mod, _arg, out):
        tensor = out[1]
        if tensor is None:
            raise ValueError("native eager attention weights unavailable")
        collected["route"] = tensor[:, head, position].float()

    with ExitStack() as stack:
        for module, hook in (
            (attention.q_proj, replace),
            (attention.k_proj, keys),
            (attention.v_proj, values),
            (attention, weights),
        ):
            stack.callback(module.register_forward_hook(hook).remove)
        stack.callback(attention.o_proj.register_forward_pre_hook(head_input).remove)
        x = torch.tensor([ids], device=device).expand(count, -1).contiguous()
        unit.forward_model(
            input_ids=x, use_cache=False, output_attentions=True, logits_to_keep=1, return_dict=True
        )
    return collected


def altered_date_row(row, slot, model, tok, encode_chat, alternate):
    """Change only one selected date, verifying that all other native positions survive."""
    a = row["native"][model]
    begin, end = row["spans"][f"source.{slot}.date"]
    original = date.fromisoformat(row["records"][slot]["date"])
    changed = original.replace(year=alternate)
    prompt = (
        row["prompt"][:begin]
        + row["prompt"][begin:end].replace(str(original.year), str(changed.year))
        + row["prompt"][end:]
    )
    b = encode_chat(tok, model, prompt, (), row["spans"])
    edited = source_slots(row, model)[slot]
    if len(a["ids"]) != len(b["ids"]) or not set(
        i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)) if x != y
    ) <= set(edited):
        return None
    return b["ids"]


def random_norm(delta, seed):
    gen = torch.Generator(device=delta.device).manual_seed(seed)
    norm = torch.randn(delta.shape, device=delta.device, generator=gen)
    return norm * (delta.norm() / norm.norm().clamp_min(1e-12))


@torch.inference_mode()
def continuation_margins(unit, ids, layer, head, receiver, deltas, good, foil):
    """Full teacher-forced margin after a head edit with later native layers live."""
    attention = unit.text_backbone.layers[layer].self_attn
    start = head * attention.head_dim
    stop = start + attention.head_dim
    batch = len(deltas) + 1

    def edit(_module, inputs):
        x = inputs[0].clone()
        for row, delta in enumerate(deltas, 1):
            source = x[row, receiver, start:stop]
            source.copy_(source.float() + delta)
        return (x, *inputs[1:])

    def score(answer):
        x = torch.tensor([ids + answer[:-1]], device="cuda").expand(batch, -1).contiguous()
        y = torch.tensor(answer, device="cuda")[None, :, None].expand(batch, -1, -1)
        output = unit.forward_model(
            input_ids=x, use_cache=False, logits_to_keep=len(answer), return_dict=True
        ).logits
        return output.float().log_softmax(-1).gather(-1, y).sum((1, 2))

    with ExitStack() as stack:
        stack.callback(attention.o_proj.register_forward_pre_hook(edit).remove)
        return (score(good) - score(foil)).tolist()


@torch.inference_mode()
def measure(unit, a, b, model, tok, encode_chat, cand, seeds):
    layer, head = cand["layer"], cand["head"]
    ar = a["native"][model]
    left, right, q1, q2 = seeds
    s, o = a["source_slot"], b["source_slot"]
    slots = source_slots(a, model)
    receiver = ar["receiver"]
    bh = left[layer].head_output[receiver, head]
    width = unit.text_backbone.layers[layer].self_attn.head_dim
    begin = head * width
    clean_q = q1[layer][begin : begin + width]
    target_q = q2[layer][begin : begin + width]
    peer_list = [i for i in range(q1[layer].numel() // width) if i != head]
    if not peer_list:
        return None
    peer = max(
        peer_list, key=lambda h: float((q2[layer] - q1[layer])[h * width : (h + 1) * width].norm())
    )
    peer_delta = (q2[layer] - q1[layer])[peer * width : (peer + 1) * width].float()
    seed = 61036 + layer * 137 + head
    scale = (target_q.float() - clean_q.float()).norm()
    learned = (clean_q.float() + peer_delta * (scale / peer_delta.norm().clamp_min(1e-12))).to(
        clean_q.dtype
    )
    norm_q = (clean_q.float() + random_norm(target_q.float() - clean_q.float(), seed)).to(
        clean_q.dtype
    )
    r = routing_rows(unit, ar["ids"], layer, head, receiver, (clean_q, target_q, learned, norm_q))
    dq = r["message"] - r["message"][0]
    floor = float((r["message"][0] - bh.float()).norm())
    if not torch.equal(r["route"][0], r["route"][1]) or float(dq[1].norm()) != 0:
        raise ValueError("same-shape identity routing fails")
    contrast = r["route"][:, list(slots[o])].sum(-1) - r["route"][:, list(slots[s])].sum(-1)
    route = contrast - contrast[0]
    natural_head = right[layer].head_output[receiver, head].float() - bh.float()
    q_axis = contrast_projection(
        dq[2], torch.zeros_like(dq[2]).cpu(), natural_head.cpu(), noise_floor=10 * floor
    )

    new_year = next(
        year
        for year in (2044, 2045, 2047, 2049)
        if all(str(year) != row["date"][:4] for row in a["records"])
    )
    vids = [altered_date_row(a, slot, model, tok, encode_chat, new_year) for slot in (s, o)]
    names = ["identity", "route", "route_learned_norm", "route_random_norm"]
    deltas = list(dq[1:])
    content = None
    if all(x is not None for x in vids):
        edits = [capture(unit, ids, "cuda")[0] for ids in vids]
        kv = head // (left[layer].weights.shape[0] // left[layer].values.shape[0])
        v_deltas = []
        for edit, slot in zip(edits, (s, o), strict=True):
            idx = list(slots[slot])
            vals = edit[layer].values[kv, idx].float() - left[layer].values[kv, idx].float()
            v_deltas.append(r["route"][0, idx] @ vals)
        content = {
            "edited_year": new_year,
            "selected_l2": float(v_deltas[0].norm()),
            "irrelevant_l2": float(v_deltas[1].norm()),
        }
        target, irrelevant = v_deltas
        matched = irrelevant * (target.norm() / irrelevant.norm().clamp_min(1e-12))
        names += [
            "selected_content",
            "irrelevant_content",
            "content_irrelevant_norm",
            "content_random_norm",
        ]
        deltas += [target, irrelevant, matched, random_norm(target, seed + 1)]
    local = replay_receiver_layer(
        unit, ar["ids"], layer, head, receiver, deltas, device="cuda", use_deltas=True
    )
    write = local["mlp_write_before"]
    restore = local["mlp_write_after"]
    count = len(deltas)
    if not torch.equal(restore[1 + count :], restore[:1].expand_as(restore[1 + count :])):
        raise ValueError("receiving MLP restoration differs from its clean write")
    if not torch.equal(write[0], write[1]):
        raise ValueError("same-batch identity MLP write differs")
    layer_out = local["layer_write"]
    arms = {}
    for j, name in enumerate(names, 1):
        arms[name] = {
            "head_delta_l2": float(deltas[j - 1].norm()),
            "mlp_delta_l2": float((write[j] - write[0]).norm()),
            "layer_delta_l2": float((layer_out[j] - layer_out[0]).norm()),
            "restored_layer_delta_l2": float((layer_out[j + count] - layer_out[0]).norm()),
        }
    correct_index = a["options"].index(a["answer"])
    alternative_index = a["options"].index(b["answer"])
    clean_answer = ar["answers"][correct_index]
    alternative_answer = ar["answers"][alternative_index]
    route_output = continuation_margins(
        unit, ar["ids"], layer, head, receiver, deltas[:4], alternative_answer, clean_answer
    )
    for j, name in enumerate(names[:4], 1):
        arms[name]["alternate_minus_correct_margin_change"] = route_output[j] - route_output[0]
    if content is not None:
        alt_date = date.fromisoformat(a["source_date"]).replace(year=new_year).isoformat()
        alt_text = str(new_year) if a["is_year"] else render_date(alt_date, "day_first")
        counterfactual = encode_chat(tok, model, a["prompt"], (alt_text,))["answers"][0]
        content_output = continuation_margins(
            unit,
            ar["ids"],
            layer,
            head,
            receiver,
            [deltas[0], *deltas[4:]],
            counterfactual,
            clean_answer,
        )
        for j, name in enumerate(names[4:], 2):
            arms[name]["edited_minus_correct_margin_change"] = content_output[j] - content_output[0]
        content["output_identity_drift"] = content_output[1] - content_output[0]
    return {
        **cand,
        "recipient": a["id"],
        "donor": b["id"],
        "source_spans": slots,
        "query_index": receiver,
        "clean_floor_head_l2": floor,
        "alternate_pair_route_shift": float(route[2]),
        "route_learned_norm_shift": float(route[3]),
        "route_random_norm_shift": float(route[4]),
        "route_natural_head_projection": q_axis,
        "route_output_identity_drift": route_output[1] - route_output[0],
        "content": content,
        "arms": arms,
        "peer_head": peer,
        "source_anchors": a["shared_source_text_anchors"],
        "query_anchor_kind": "native_assistant_receiver",
    }


def summarize_native(rows):
    by_site = defaultdict(list)
    for r in rows:
        by_site[r["task"], r["axis"], r["layer"], r["head"]].append(r)
    return [
        {
            "task": task,
            "axis": axis,
            "layer": layer,
            "head": head,
            "rows": len(block),
            "routing_shift": paired_bootstrap(
                (r["family"], r["alternate_pair_route_shift"]) for r in block
            ),
            "learned_advantage": paired_bootstrap(
                (r["family"], r["alternate_pair_route_shift"] - r["route_learned_norm_shift"])
                for r in block
            ),
            "norm_advantage": paired_bootstrap(
                (r["family"], r["alternate_pair_route_shift"] - r["route_random_norm_shift"])
                for r in block
            ),
            "selected_content_advantage": paired_bootstrap(
                (r["family"], r["content"]["selected_l2"] - r["content"]["irrelevant_l2"])
                for r in block
                if r["content"]
            ),
            "signed_route_output": paired_bootstrap(
                (r["family"], r["arms"]["route"]["alternate_minus_correct_margin_change"])
                for r in block
            ),
            "signed_content_output": paired_bootstrap(
                (r["family"], r["arms"]["selected_content"]["edited_minus_correct_margin_change"])
                for r in block
                if r["content"]
            ),
        }
        for (task, axis, layer, head), block in by_site.items()
    ]
