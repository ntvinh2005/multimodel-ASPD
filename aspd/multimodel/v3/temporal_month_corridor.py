"""Token-local propagation and native-operation restoration for Experiment B."""

from contextlib import ExitStack

import torch

from aspd.multimodel.v3.temporal_receiver_paths import _BoundaryReached


def restore_site(output, baseline, token):
    """Restore a native operation at one token, preserving its other output rows."""
    if output.shape[1:] != baseline.shape or output.ndim != 3:
        raise ValueError("restoration requires a clean [tokens, hidden] baseline")
    restored = output.clone()
    restored[:, token] = baseline[token]
    return restored


@torch.no_grad()
def trace_month_corridor(model, record, layer, head, edits, *, restore=None, probe_l15=None):
    """Trace a batched L14 Down intervention with all off-span block states clamped.

    Each row is an independent perturbation. The first row must be a zero edit.
    A native operation restoration replaces only its output at the final source
    token with the clean output. Thus a restoration tests mediation by that native
    write under the corridor boundary, without claiming rank-one edge isolation.
    """
    layers = model.model.layers
    src = record["source"]
    token = src[-1]
    ids = torch.tensor(record["ids"], device=edits.device)
    if (
        edits.ndim != 2
        or len(edits) < 2
        or torch.count_nonzero(edits[0])
        or not 14 < layer < len(layers)
        or not 0 <= src[0] <= token < record["positions"]["query"] < len(ids)
    ):
        raise ValueError("invalid Gemma corridor edit or token coordinates")
    if restore and (not 14 < restore[0] < layer or restore[1] not in ("attn", "mlp")):
        raise ValueError("native restoration must follow the source and precede the receiver")
    mask = torch.ones(len(ids), dtype=torch.bool, device=edits.device)
    mask[src] = False
    captured = {}

    def edit(_m, _a, out):
        if not torch.equal(out, out[0].expand_as(out)):
            raise ValueError("native batch rows disagree before the edit")
        y = out.clone()
        y[:, token] += edits.to(y.dtype)
        if torch.count_nonzero(y[:, :token] - out[:, :token]) or torch.count_nonzero(
            y[:, token + 1 :] - out[:, token + 1 :]
        ):
            raise ValueError("a source edit changed output at an unrelated position")
        return y

    def clamp(j):
        def hook(_m, _a, out):
            x = out[0] if isinstance(out, tuple) else out
            y = x.clone()
            y[:, mask] = x[0, mask]
            captured[f"L{j:02d}.residual"] = y[:, src].cpu()
            return (y, *out[1:]) if isinstance(out, tuple) else y

        return hook

    def write(j, name):
        def hook(_m, _a, out):
            y = out[0] if isinstance(out, tuple) else out
            captured[f"L{j:02d}.{name}"] = y[:, src].cpu()
            if restore == (j, name):
                z = restore_site(y, y[0], token)
                return (z, *out[1:]) if isinstance(out, tuple) else z
            return out

        return hook

    def component(_m, inputs):
        captured["L15.down_7417_e"] = (inputs[0][:, src].float() @ probe_l15).cpu()

    def value(_m, args, out):
        attn = layers[layer].self_attn
        y = out.reshape(len(edits), len(ids), -1, attn.head_dim)
        kv = head // (attn.config.num_attention_heads // y.shape[2])
        captured["v_input"] = args[0][:, src].cpu()
        captured["value"] = y[:, src, kv].cpu()
        captured["outside_v_max_delta"] = float((y[:, mask] - y[0, mask]).abs().max())
        raise _BoundaryReached

    with ExitStack() as scope:
        scope.callback(layers[14].mlp.down_proj.register_forward_hook(edit).remove)
        if probe_l15 is not None:
            scope.callback(layers[15].mlp.down_proj.register_forward_pre_hook(component).remove)
        for j in range(14, layer):
            scope.callback(layers[j].register_forward_hook(clamp(j)).remove)
            if j > 14:
                scope.callback(layers[j].self_attn.register_forward_hook(write(j, "attn")).remove)
                scope.callback(layers[j].mlp.register_forward_hook(write(j, "mlp")).remove)
        scope.callback(layers[layer].self_attn.v_proj.register_forward_hook(value).remove)
        try:
            model(
                input_ids=ids[None].expand(len(edits), -1).contiguous(),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
        except _BoundaryReached:
            pass
        else:
            raise ValueError("source replay did not reach the native value projection")
    if captured["outside_v_max_delta"] > 1e-5:
        raise ValueError("the off-span boundary allows a change in native late-V output")
    return captured
