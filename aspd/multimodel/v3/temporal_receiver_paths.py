"""Replay the native attention-to-MLP path within a single receiver layer."""

from __future__ import annotations

from contextlib import ExitStack

import torch


class _BoundaryReached(Exception):
    """Stop the forward pass after recording the isolated decoder layer."""


@torch.no_grad()
def replay_receiver_layer(
    unit, ids, layer, head, receiver, replacements, *, device, use_deltas=False
):
    """Keep the external input fixed and change just one native head receiver.

    The replay includes a clean row, each proposed message edit, and each
    edit with the clean MLP write restored. Native normalization and residual
    paths run normally. The forward stops at this layer's output.
    """
    if not replacements:
        raise ValueError("receiver replay needs at least one perturbation")
    block = unit.text_backbone.layers[layer]
    attention, mlp = block.self_attn, block.mlp
    width = attention.head_dim
    start = head * width
    count = len(replacements)
    batch = 1 + 2 * count
    observed = {}

    def capture_input(_module, inputs):
        # Earlier layers execute once for each identical input row.
        observed["layer_input"] = inputs[0]

    def edit_head(_module, inputs):
        clean = inputs[0]
        x = clean.clone()
        for k, value in enumerate(replacements):
            for row in (1 + k, 1 + count + k):
                slot = x[row, receiver, start : start + width]
                slot.copy_(slot.float() + value if use_deltas else value)
        observed["receiver_input_before"] = clean
        observed["receiver_input_after"] = x
        return (x, *inputs[1:])

    def record(name):
        def save(_module, _inputs, output):
            observed[name] = output

        return save

    def restore_mlp(_module, _inputs, output):
        observed["mlp_write_before"] = output
        y = output.clone()
        y[1 + count :, receiver] = output[0, receiver]
        observed["mlp_write_after"] = y
        return y

    def stop(_module, _inputs, output):
        observed["layer_write"] = output[0] if isinstance(output, tuple) else output
        raise _BoundaryReached

    with ExitStack() as hooks:
        handles = (
            block.register_forward_pre_hook(capture_input),
            attention.o_proj.register_forward_pre_hook(edit_head),
            attention.o_proj.register_forward_hook(record("attention_write")),
            mlp.gate_proj.register_forward_hook(record("gate_projection")),
            mlp.up_proj.register_forward_hook(record("up_projection")),
            mlp.register_forward_hook(restore_mlp),
            block.register_forward_hook(stop),
        )
        for handle in handles:
            hooks.callback(handle.remove)
        try:
            unit.forward_model(
                input_ids=torch.tensor([ids], device=device).expand(batch, -1).contiguous(),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
        except _BoundaryReached:
            pass
        else:
            raise RuntimeError("native decoder replay missed its boundary")

    incoming = observed["layer_input"]
    if not torch.equal(incoming, incoming[:1].expand_as(incoming)):
        raise ValueError("external residual inputs changed across receiver-only intervention rows")
    before, after = observed["receiver_input_before"], observed["receiver_input_after"]
    if not torch.equal(before, before[:1].expand_as(before)):
        raise ValueError("external attention messages changed before the local intervention")
    allowed = after.clone()
    allowed[:, receiver, start : start + width] = before[:, receiver, start : start + width]
    if not torch.equal(allowed, before):
        raise ValueError("an outgoing message outside the isolated receiver was modified")
    for field in ("attention_write", "mlp_write_before", "layer_write"):
        other = observed[field].clone()
        other[:, receiver] = other[0, receiver].clone()
        if not torch.equal(other, other[:1].expand_as(other)):
            raise ValueError(f"receiver-only edit changed another token: {field}")
    return {name: value[:, receiver].float() for name, value in observed.items()}
