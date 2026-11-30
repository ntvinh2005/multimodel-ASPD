"""Fixed-recipient attention value swaps at token-matched numeral spans."""

from __future__ import annotations

from contextlib import ExitStack

import torch

from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice
from aspd.multimodel.v3.temporal_context_attention import ReceiverReached


def _expanded_values(slice_, positions):
    heads = slice_.weights.shape[0]
    if heads % slice_.values.shape[0]:
        raise ValueError("unexpected grouped-query layout")
    return (
        slice_.values[:, positions]
        .float()
        .repeat_interleave(heads // slice_.values.shape[0], dim=0)
    )


def span_delta(clean, receiver, positions, donor=None, donor_positions=None):
    """Use the recipient's actual weights at corresponding donor-value positions."""
    if (
        not positions
        or len(set(positions)) != len(positions)
        or min(positions) < 0
        or max(positions) >= receiver
    ):
        raise ValueError("a number message must come from distinct strict-prefix positions")
    original = _expanded_values(clean, positions)
    if donor is None:
        replacement = torch.zeros_like(original)
    else:
        if donor_positions is None or len(positions) != len(donor_positions):
            raise ValueError("number message spans must match in token count")
        replacement = _expanded_values(donor, donor_positions)
        if replacement.shape != original.shape:
            raise ValueError("donor head layout differs from recipient")
    routing = clean.weights[:, receiver, positions].float()
    return (routing[..., None] * (replacement - original)).sum(dim=1)


@torch.no_grad()
def capture_layers(net, ids, specs, device):
    """Capture native values, probabilities and O inputs in one clean eager pass."""
    states = {layer: {} for layer in specs}
    last_layer = max(specs)
    with ExitStack() as stack:
        for layer, spec in specs.items():
            attention = net.model.layers[layer].self_attn
            head_dim = attention.head_dim
            state = states[layer]

            def values(_module, _args, result, state=state, head_dim=head_dim):
                state["values"] = result[0].reshape(result.shape[1], -1, head_dim).transpose(0, 1)

            def heads(_module, args, state=state, head_dim=head_dim):
                state["head_output"] = args[0][0].reshape(args[0].shape[1], -1, head_dim)

            def weights(_module, _args, result, state=state, stop=layer == last_layer):
                if result[1] is None:
                    raise ValueError("eager native forward failed to expose attention weights")
                state["weights"] = result[1][0]
                if stop:
                    raise ReceiverReached

            stack.callback(attention.v_proj.register_forward_hook(values).remove)
            stack.callback(
                net.get_submodule(spec.module_path).register_forward_pre_hook(heads).remove
            )
            stack.callback(attention.register_forward_hook(weights).remove)
        try:
            net(
                input_ids=torch.tensor([ids], device=device),
                output_attentions=True,
                use_cache=False,
            )
        except ReceiverReached:
            pass
        else:
            raise ValueError("native forward missed the final nominated attention receiver")
    traces = {layer: AttentionSlice(**state) for layer, state in states.items()}
    return traces, {layer: trace.verify() for layer, trace in traces.items()}
