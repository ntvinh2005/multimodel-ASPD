"""Isolated query-token messages, live Q mediation, and receiver-clamped source K swaps."""

from __future__ import annotations

from contextlib import ExitStack

import torch

from aspd.multimodel.v3.phase31b_native import (
    native_capture,
    random_norm,
    routing_rows,
    source_slots,
)


def hook(stack, module, callback, *, pre=False):
    handle = (
        module.register_forward_pre_hook(callback)
        if pre
        else module.register_forward_hook(callback)
    )
    stack.callback(handle.remove)


def late_attention(unit, site):
    layer, head = site
    module = unit.text_backbone.layers[layer].self_attn
    width = module.head_dim
    return module, slice(head * width, (head + 1) * width)


def q_gradient(unit, ids, target, qpos, direction):
    """Autograd screen around the exact receiver's pre-RoPE native query slice."""
    layer, _ = target
    attention, sl = late_attention(unit, target)
    parents = []
    scalar = []
    with torch.enable_grad(), ExitStack() as stack:
        for block in unit.text_backbone.layers[:layer]:

            def capture_parent(_mod, args):
                parents.append(args[0])

            hook(stack, block.self_attn.o_proj, capture_parent, pre=True)

        def capture_q(_mod, _args, out):
            scalar.append(out[0, qpos, sl].float() @ direction)

        hook(stack, attention.q_proj, capture_q)
        model = unit.forward_model
        x = model.get_input_embeddings()(torch.tensor([ids], device=direction.device)).detach()
        model(
            inputs_embeds=x.requires_grad_(True),
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
        gradients = torch.autograd.grad(scalar[0], parents)
    return [g[0, qpos].detach().float() for g in gradients]


def entity_candidates(left, right, a, b, model, qpos, gradients):
    x = a["native"][model]["spans"]["query.entity"]["indices"]
    y = b["native"][model]["spans"]["query.entity"]["indices"]
    if x != y:
        return []
    options = []
    for layer, g in enumerate(gradients):
        la, lb = left[layer], right[layer]
        weights = la.weights[:, qpos, x].float()
        dv = lb.values[:, x].float() - la.values[:, x].float()
        expanded = dv.repeat_interleave(weights.shape[0] // dv.shape[0], dim=0)
        message = (weights[..., None] * expanded).sum(dim=1)
        scores = (g.reshape_as(message) * message).sum(-1)
        for head, score in enumerate(scores.tolist()):
            options.append((layer, head, score, message[head]))
    return options


@torch.inference_mode()
def parent_to_reader(
    unit, ids, parent, reader, qpos, delta, control, slots, month_tokens, device="cuda"
):
    """Use an isolated O-input edit and restore only the downstream pre-RoPE Q."""
    if parent[0] >= reader[0]:
        raise ValueError("parent must precede receiver")
    upstream, left = late_attention(unit, parent)
    downstream, right = late_attention(unit, reader)
    observed = {}
    ref = {}
    batch = 5

    def starting(_mod, args):
        old = args[0]
        if not torch.equal(old, old[:1].expand_as(old)):
            raise ValueError("parallel rows changed before the upstream edit")
        x = old.clone()
        for row, v in ((2, delta), (3, delta), (4, control)):
            x[row, qpos, left] = old[row, qpos, left].float() + v
        outside = x.clone()
        outside[:, qpos, left] = old[:, qpos, left]
        if not torch.equal(outside, old):
            raise ValueError("parent injection reached unrelated O input")
        return (x, *args[1:])

    def restore(_mod, _args, out):
        observed["q"] = out[:, qpos, right].float()
        q = out.clone()
        q[3, qpos, right] = out[0, qpos, right]
        return q

    def preserve(_mod, _args, out):
        src = out[:, :qpos]
        if not torch.equal(src, src[:1].expand_as(src)):
            raise ValueError("parent edit changed a pre-receiver source projection")

    def reader_output(_mod, _args, out):
        observed["route"] = out[1][:, reader[1], qpos].float()

    with ExitStack() as stack:
        hook(stack, upstream.o_proj, starting, pre=True)
        hook(stack, downstream.q_proj, restore)
        for module in (downstream.k_proj, downstream.v_proj):
            hook(stack, module, preserve)
        hook(stack, downstream, reader_output)
        input_ids = torch.tensor([ids], device=device).expand(batch, -1).contiguous()
        logits = (
            unit.forward_model(
                input_ids=input_ids, use_cache=False, logits_to_keep=1, return_dict=True
            )
            .logits[:, 0]
            .float()
        )
        ref["logits"] = logits[:, month_tokens[1]] - logits[:, month_tokens[0]]
    q = observed["q"]
    p = observed["route"]
    if (
        not torch.equal(q[0], q[1])
        or not torch.equal(p[0], p[1])
        or ref["logits"][0] != ref["logits"][1]
    ):
        raise ValueError("same-batch live-corridor identity failed")
    return q, p, ref["logits"]


def swap_names(row, model, tok):
    """Keep both date strings and the continuation exactly fixed."""
    first, second = (row["spans"][f"source.{i}.entity"] for i in (0, 1))
    a, b = first
    c, d = second
    text = row["prompt"]
    changed = text[:a] + text[c:d] + text[b:c] + text[a:b] + text[d:]
    old = row["native"][model]["ids"]
    new = tok(changed, add_special_tokens=True)["input_ids"]
    if len(old) != len(new):
        return None
    diff = {i for i, (x, y) in enumerate(zip(old, new, strict=True)) if x != y}
    entity = set(row["native"][model]["spans"]["source.0.entity"]["indices"])
    entity.update(row["native"][model]["spans"]["source.1.entity"]["indices"])
    return new if diff and diff <= entity else None


@torch.inference_mode()
def key_measure(unit, row, model, tok, site, device="cuda"):
    """Recompute native K routing with clean Q/V; clamp all other head outputs."""
    n = row["native"][model]
    donor = swap_names(row, model, tok)
    if donor is None:
        return None
    module, head_slice = late_attention(unit, site)
    width = module.head_dim
    head = site[1]
    qpos = n["receiver"]
    attn = module.config
    group = head // (attn.num_attention_heads // attn.num_key_value_heads)
    key_slice = slice(group * width, (group + 1) * width)
    slots = source_slots(row, model)
    selected, alternate = slots[row["source_slot"]], slots[1 - row["source_slot"]]
    columns = list(selected + alternate)
    keys = []
    with ExitStack() as stack:

        def capture(_module, _args, out):
            keys.append(out[0, columns, key_slice].float())

        hook(stack, module.k_proj, capture)
        for ids in (n["ids"], donor):
            unit.forward_model(
                input_ids=torch.tensor([ids], device=device),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
    delta = keys[1] - keys[0]
    peer = random_norm(delta, 8801 + site[0] * 129 + head)
    saved = {}

    def edit(_module, _args, out):
        y = out.clone()
        y[2, columns, key_slice] = (out[2, columns, key_slice].float() + delta).to(out.dtype)
        y[3, columns, key_slice] = (out[3, columns, key_slice].float() + peer).to(out.dtype)
        return y

    def route(_module, _args, out):
        saved["p"] = out[1][:, head, qpos].float()

    def check(_module, _args, out):
        if not torch.equal(out, out[:1].expand_as(out)):
            raise ValueError("K intervention changed native Q or V")

    def clamp(_module, args):
        x = args[0]
        clean = x[:1].expand_as(x).clone()
        clean[:, qpos, head_slice] = x[:, qpos, head_slice]
        saved["message"] = clean[:, qpos, head_slice].float()
        return (clean, *args[1:])

    with ExitStack() as stack:
        hook(stack, module.k_proj, edit)
        hook(stack, module.q_proj, check)
        hook(stack, module.v_proj, check)
        hook(stack, module, route)
        hook(stack, module.o_proj, clamp, pre=True)
        ids = torch.tensor([n["ids"]], device=device).expand(4, -1).contiguous()
        z = (
            unit.forward_model(
                input_ids=ids,
                use_cache=False,
                output_attentions=True,
                logits_to_keep=1,
                return_dict=True,
            )
            .logits[:, 0]
            .float()
        )
    p = saved["p"]
    if not torch.equal(p[0], p[1]) or not torch.equal(z[0], z[1]):
        raise ValueError("same-batch K identity failed")
    raw = p[:, list(alternate)].sum(-1) - p[:, list(selected)].sum(-1)
    correct = row["options"].index(row["answer"])
    margin = z[:, n["answers"][1 - correct][0]] - z[:, n["answers"][correct][0]]
    return {
        "route_shift": float(raw[2] - raw[0]),
        "norm_route": float(raw[3] - raw[0]),
        "output_margin": float(margin[2] - margin[0]),
        "norm_margin": float(margin[3] - margin[0]),
        "head_message_l2": float((saved["message"][2] - saved["message"][0]).norm()),
        "kv_group": group,
    }


def paired_capture(unit, a, b, model):
    return tuple(native_capture(unit, r["native"][model]["ids"]) for r in (a, b))


def early_message(unit, a, b, model, site, state):
    (left, qa), (_, qb) = state
    n = a["native"][model]
    layer, head = site
    width = left[layer].head_output.shape[-1]
    sl = slice(head * width, (head + 1) * width)
    diff = qb[layer][sl].float() - qa[layer][sl].float()
    route = routing_rows(unit, n["ids"], layer, head, n["receiver"], [None, diff], use_deltas=True)
    return route["message"][2] - route["message"][0]
