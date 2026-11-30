"""Attribute and patch a prefix value message to a single O/7419 receiver."""

from __future__ import annotations

from contextlib import ExitStack

import torch

from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice


class ReceiverReached(Exception):
    """Stop after the selected receiver independently of downstream computation."""


@torch.no_grad()
def capture_receiver(model, spec, input_ids, device):
    block = model.model.layers[spec.matrix.layer]
    attention = block.self_attn
    state = {}

    def values(_module, _args, result):
        state["values"] = result[0].reshape(result.shape[1], -1, attention.head_dim).transpose(0, 1)

    def heads(_module, args):
        state["output"] = args[0][0].reshape(args[0].shape[1], -1, attention.head_dim)

    def weights(_module, _args, result):
        if result[1] is None:
            raise ValueError("eager attention did not expose post-softmax weights")
        state["weights"] = result[1][0]
        raise ReceiverReached

    with ExitStack() as stack:
        stack.callback(attention.v_proj.register_forward_hook(values).remove)
        stack.callback(attention.o_proj.register_forward_pre_hook(heads).remove)
        stack.callback(attention.register_forward_hook(weights).remove)
        try:
            model(input_ids=torch.tensor([input_ids], device=device), output_attentions=True,
                  use_cache=False, return_dict=True)
        except ReceiverReached:
            pass
        else:
            raise RuntimeError("role-signal routing capture missed its receiver")
    trace = AttentionSlice(state["weights"], state["values"], state["output"])
    return trace, trace.verify()


def span_message(native, receiver, sources):
    """Only causal source positions contribute, with native GQA layout preserved."""
    if not sources or min(sources) < 0 or max(sources) >= receiver:
        raise ValueError("only strict prefix tokens may supply the message")
    slices, masses = [], []
    for h in range(native.weights.shape[0]):
        vector, mass, _ = native.message(h, receiver, sources)
        slices.append(vector)
        masses.append(mass)
    return torch.stack(slices), torch.tensor(masses, device=native.weights.device)


def content_delta(clean, donor):
    """Swap per-head value content, retaining the recipient's own prefix routing mass."""
    values, mass = clean
    d_values, d_mass = donor
    if values.shape != d_values.shape or mass.shape != d_mass.shape:
        raise ValueError("donor and recipient attention layouts differ")
    reciprocal = torch.where(d_mass > 0, 1 / d_mass, 0)
    ratio = mass * reciprocal
    return torch.where(d_mass[:, None] > 0, ratio[:, None] * d_values - values, 0)


@torch.no_grad()
def patch_receiver(model, spec, ids, position, clean_input, read, arms, device):
    """Verify exact destination-only patch in the native eager forward."""
    results = {}
    attention = model.get_submodule(spec.module_path)
    native_ids = torch.tensor([ids], device=device)
    for label, delta in arms.items():
        def hook(_module, args, *, label=label, delta=delta):
            native = args[0]
            source = native[0, position].float()
            if not torch.equal(source, clean_input):
                raise ValueError("unbatched eager clean O receiver is not reproducible")
            y = native.clone()
            y[0, position] = source + delta.flatten()
            if not torch.equal(y[:, :position], native[:, :position]) or not torch.equal(
                y[:, position + 1 :], native[:, position + 1 :]
            ):
                raise ValueError("role span patch edited another receiver")
            changed = y[0, position].float()
            applied = changed - source
            results[label] = {
                "requested_l2": float(delta.norm()), "applied_l2": float(applied.norm()),
                "projection_delta": float(changed @ read - source @ read),
                "reference_projection_delta": float(applied.double() @ read.double()),
            }
            raise ReceiverReached

        handle = attention.register_forward_pre_hook(hook)
        try:
            model(input_ids=native_ids, output_attentions=True, use_cache=False, return_dict=True)
        except ReceiverReached:
            pass
        else:
            raise RuntimeError("role span intervention missed its native O receiver")
        finally:
            handle.remove()
    return results
