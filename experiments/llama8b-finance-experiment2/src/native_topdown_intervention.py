"""Exact native diagnostic swaps and frozen-support ASPD group edits."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch import nn


def resolve_pairs(actor, donor, names):
    """Resolve exact physical modules before installing any hook or rebinding."""
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    names = tuple(names)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate physical module in native scope")
    pairs = []
    for name in names:
        a, b = (m.get_submodule(name) for m in (actor, donor))
        if (type(a) is not type(b) or not isinstance(a, (nn.Linear, nn.Embedding, LlamaRMSNorm))
                or not isinstance(a.weight, nn.Parameter)
                or not isinstance(b.weight, nn.Parameter)
                or a.weight.shape != b.weight.shape or a.weight.dtype != b.weight.dtype
                or a.weight.device != b.weight.device or a.weight.requires_grad or b.weight.requires_grad
                or getattr(a, "bias", None) is not None or getattr(b, "bias", None) is not None
                or a.training or b.training
                or getattr(a, "variance_epsilon", None) != getattr(b, "variance_epsilon", None)):
            raise ValueError(f"Native weight pair is incompatible: {name}")
        pairs.append((a, b))
    return pairs


@contextmanager
def full_native(pairs):
    """Bind donor weights for the whole call. Original Parameters remain intact."""
    with ExitStack() as leases:
        for actor, donor in pairs:
            old = actor.weight
            leases.callback(setattr, actor, "weight", old)
            actor.weight = donor.weight
        yield


@contextmanager
def prompt_native(model, pairs, ids, *, generation):
    """Use exact donor outputs on prompt positions only. Keep later Finance calls."""
    calls = 0
    seen = [0] * len(pairs)
    n = len(ids)

    def first(_, args, kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            supplied = kwargs.get("input_ids", args[0] if args else None)
            if (not isinstance(supplied, torch.Tensor) or supplied.ndim != 2
                    or supplied.shape[0] != 1 or supplied.shape[1] < n
                    or (generation and supplied.shape[1] != n)
                    or supplied[0, :n].tolist() != ids):
                raise ValueError("Native prefill does not match the exact frozen prompt")
        elif not generation:
            raise ValueError("Fixed scorer unexpectedly used multiple native forwards")

    def replace(donor, index, actor, args, y):
        if not calls:
            raise ValueError("Physical projection executed before the native prefill guard")
        if calls != 1:
            return None
        x = args[0]
        if x.shape[1] < n or x.shape[:2] != y.shape[:2]:
            raise ValueError("Projection does not expose the full prompt token axis")
        seen[index] += 1
        if donor.weight is actor.weight:
            return None
        if x.shape[1] == n:
            return donor(x)
        out = y.clone()
        # This is a row-local module. Use the same input shape to avoid changing
        # the GEMM path, then leave scored continuation rows exactly as Finance computed them.
        out[:, :n] = donor(x)[:, :n]
        return out

    with ExitStack() as hooks:
        hooks.callback(model.register_forward_pre_hook(first, with_kwargs=True).remove)
        for i, (actor, donor) in enumerate(pairs):
            hooks.callback(actor.register_forward_hook(partial(replace, donor, i)).remove)
        yield
        if not calls or any(n != 1 for n in seen):
            raise ValueError("Not every donor weight ran exactly once in prompt prefill")


def group_delta(x, actor, donor, occurrences, *, chunk_size=256):
    """Sum existing rank-one intervention writes on their frozen occurrence masks."""
    u, v = actor
    if x.ndim != 2 or v.shape[1] != x.shape[1] or x.dtype != torch.float32:
        raise ValueError("Group edit requires physical FP32 rows aligned to factors")
    output = x.new_zeros((len(x), u.shape[1]))
    # One occurrence per site, token and component. The caller verifies and freezes it.
    for rows in occurrences.split(chunk_size):
        t, i = rows.to(x.device).unbind(1)
        selected = x[t]
        change = -((selected * v[i]).sum(dim=-1, keepdim=True) * u[i])
        if donor is not None:
            du, dv = donor
            change += (selected * dv[i]).sum(dim=-1, keepdim=True) * du[i]
        output.index_add_(0, t, change)
    return output


def frozen_group(sites, factors, gates, selection, *, actor="finance", donor="base"):
    """Use the clean paired support. Site and feature identity are independent."""
    if not selection or actor not in factors or (donor is not None and donor not in factors):
        raise ValueError("Missing group scope or physical owner")
    patches, counts = [], {}
    for site, features in sorted(selection.items()):
        bank = sites[site]["bank"]
        source = factors[actor][site]
        target = factors[donor][site] if donor is not None else None
        if (not features or len(features) != len(set(features))
                or gates[bank].dtype != torch.bool
                or gates[bank].ndim != 2 or gates[bank].shape[1] != source[0].shape[0]
                or source[0].shape[0] != source[1].shape[0]
                or min(features) < 0 or max(features) >= gates[bank].shape[1]
                or (target is not None and any(a.shape != d.shape for a, d in zip(source, target, strict=True)))):
            raise ValueError(f"Invalid features, factors or frozen support for {site}")
        ordered = torch.tensor(sorted(features), device=gates[bank].device)
        occurrences = gates[bank][:, ordered].nonzero()
        occurrences[:, 1] = ordered[occurrences[:, 1]]
        counts[site] = len(occurrences)
        patches.append((site, partial(group_delta, actor=source, donor=target, occurrences=occurrences)))
    return patches, counts
