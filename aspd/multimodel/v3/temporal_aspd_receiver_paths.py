"""Replay one ASPD O write through the receiver's native same-layer gated MLP."""

from __future__ import annotations

from contextlib import ExitStack

import torch

from aspd.multimodel.v3.temporal_receiver_paths import _BoundaryReached


@torch.no_grad()
def replay_output_component(model, token_ids, layer, position, writes, *, device):
    """Clamp attention writes outside one receiver, then recompute the native MLP."""
    block = model.model.layers[layer]
    batch = 1 + len(writes)
    state = {}

    def patch(_module, _args, output):
        if not torch.equal(output, output[:1].expand_as(output)):
            raise ValueError("native attention writes differ before the intervention")
        edited = output.clone()
        edited[1:, position] = edited[1:, position].float() + writes
        state["attn"] = edited[:, position].float()
        return edited

    def input_for(name):
        def capture(_module, args):
            x = args[0]
            clean = x[:1].expand_as(x)
            if not torch.equal(x[:, :position], clean[:, :position]) or not torch.equal(
                x[:, position + 1 :], clean[:, position + 1 :]
            ):
                raise ValueError("isolated O edit changed an unrelated token")
            state[name] = x[:, position].float()

        return capture

    def end(_module, _args, _output):
        raise _BoundaryReached

    with ExitStack() as hooks:
        handles = [
            block.self_attn.o_proj.register_forward_hook(patch),
            block.mlp.gate_proj.register_forward_pre_hook(input_for("mlp_gate")),
            block.mlp.up_proj.register_forward_pre_hook(input_for("mlp_up")),
            block.mlp.down_proj.register_forward_pre_hook(input_for("mlp_down")),
            block.register_forward_hook(end),
        ]
        for handle in handles:
            hooks.callback(handle.remove)
        try:
            ids = torch.tensor([token_ids], device=device).expand(batch, -1).contiguous()
            model(input_ids=ids, use_cache=False, logits_to_keep=1, return_dict=True)
        except _BoundaryReached:
            pass
        else:
            raise ValueError("ASPD receiver replay missed its native boundary")
    if set(state) != {"attn", "mlp_gate", "mlp_up", "mlp_down"}:
        raise ValueError("native MLP did not expose all declared receiver inputs")
    return state
