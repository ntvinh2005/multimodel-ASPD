"""Receiver-local precision and factor replay for Phase III-GG2."""

from contextlib import ExitStack

import torch
from torch.nn import functional as F


class Boundary(Exception):
    """End a measurement immediately after the target native block."""


def hook(stack, module, fn, *, pre=False, kw=False):
    register = module.register_forward_pre_hook if pre else module.register_forward_hook
    stack.callback(register(fn, with_kwargs=kw).remove)


@torch.inference_mode()
def local(
    unit,
    ids,
    layer,
    *,
    q_edits=None,
    input_edits=None,
    write_edits=None,
    query=None,
    capture_logits=False,
):
    """Run same-shaped native lanes and return the actual matrix inputs and outputs."""
    block = unit.text_backbone.layers[layer]
    attn = block.self_attn
    seen = {}

    def tap(key, edits=None, position=None):
        def save(_module, args, out):
            seen[key + "_in"] = args[0].detach()
            if edits is not None:
                out = out.clone()
                out[:, position] = (out[:, position].float() + edits).to(out.dtype)
            seen[key] = out.detach()
            return out

        return save

    def o_input(_module, args):
        x = args[0]
        seen["before_o"] = x.detach()
        if input_edits is None:
            return None
        x = x.clone()
        x[:, query] = (x[:, query].float() + input_edits).to(x.dtype)
        return (x, *args[1:])

    def attn_kwargs(_module, _args, kwargs):
        seen["rope"] = kwargs["position_embeddings"]
        seen["mask"] = kwargs["attention_mask"]

    def weights(_module, _args, out):
        seen["probability"] = out[1].detach()

    def stop(_module, _args, _out):
        raise Boundary

    with ExitStack() as stack:
        hook(stack, attn, attn_kwargs, pre=True, kw=True)
        hook(stack, attn, weights)
        hook(stack, attn.q_proj, tap("q", q_edits, query))
        hook(stack, attn.k_proj, tap("k"))
        hook(stack, attn.v_proj, tap("v"))
        hook(stack, attn.o_proj, o_input, pre=True)
        hook(stack, attn.o_proj, tap("o", write_edits, query))
        hook(stack, block.mlp.down_proj, tap("down"))
        if not capture_logits:
            hook(stack, block, stop)
        try:
            output = unit.forward_model(
                input_ids=torch.tensor(ids, device="cuda"),
                use_cache=False,
                return_dict=True,
                output_attentions=True,
                logits_to_keep=1,
            )
        except Boundary:
            pass
        else:
            if not capture_logits:
                raise ValueError("missed local block")
            seen["logits"] = output.logits[:, -1].float()
    return seen


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def reference_inputs(attn, clean, position, head, dtype):
    """Recompute affine Q/K/V from frozen weights and captured native inputs."""
    width = attn.head_dim
    heads = clean["probability"].shape[1]
    groups = clean["k"].shape[-1] // width
    kv = head // (heads // groups)
    q_slice = slice(head * width, (head + 1) * width)
    kv_slice = slice(kv * width, (kv + 1) * width)

    def lin(name, sl, pos):
        layer = getattr(attn, name + "_proj")
        bias = layer.bias[sl].to(dtype) if layer.bias is not None else None
        return F.linear(clean[name + "_in"][0, pos].to(dtype), layer.weight[sl].to(dtype), bias)

    q = lin("q", q_slice, position)
    k = lin("k", kv_slice, slice(None))
    v = lin("v", kv_slice, slice(None))
    cos, sin = (x[0].to(dtype) for x in clean["rope"])
    mask = clean["mask"]
    if mask is None:
        mask = torch.where(torch.arange(k.shape[0], device=k.device) <= position, 0.0, -torch.inf)
    else:
        mask = mask[0, 0, position, : k.shape[0]].to(dtype)
    return q, rotate(k, cos, sin), v, cos[position], sin[position], mask


def probabilities(attn, reference, delta):
    q, k, _, cos, sin, mask = reference
    logits = (rotate(q + delta, cos, sin) @ k.T) * attn.scaling
    soft = getattr(attn, "attn_logit_softcapping", None)
    if soft:
        logits = (logits / soft).tanh() * soft
    return (logits + mask).softmax(-1)


def route(p, slots, own, alt):
    return p[..., list(slots[alt])].sum(-1) - p[..., list(slots[own])].sum(-1)


def equal_norm(vector, target):
    return vector * (target.norm() / vector.norm().clamp_min(1e-12))


def weighted_values(weights, value, queries):
    """Concatenate per-query-head V updates under fixed native routing."""
    groups = value.shape[0]
    if queries % groups:
        raise ValueError("invalid grouped-query layout")
    return (weights[:, None] * value.repeat_interleave(queries // groups, dim=0)).flatten()


def split_delta(native, parts):
    covered = parts.sum(0)
    return covered, native - covered
