"""Gemma source-span intervention and selective restoration for the AB cohort."""

from contextlib import ExitStack

import torch

from aspd.multimodel.posthoc.ids import ComponentId
from aspd.multimodel.v3.temporal_receiver_paths import _BoundaryReached

COMPONENTS = {
    "G": ComponentId.from_key("gemma.L14.mlp_gate/7417"),
    "U": ComponentId.from_key("gemma.L14.mlp_up/27"),
    "B": ComponentId.from_key("gemma.L14.mlp_down/27"),
    "C": ComponentId.from_key("gemma.L14.mlp_down/1117"),
    "X": ComponentId.from_key("gemma.L15.mlp_gate/1117"),
    "A": ComponentId.from_key("gemma.L15.mlp_down/7417"),
    "V": ComponentId.from_key("gemma.L16.v/1529"),
}
ARMS = (
    "clean",
    "identity",
    "remove_G",
    "remove_U",
    "remove_X",
    "remove_B",
    "restore_A",
    "restore_L19",
    "restore_both",
    "restore_L22_V",
    "remove_A",
    "remove_V",
    "remove_B_A",
    "learned",
    "learned_restore_A",
    "learned_restore_L19",
    "learned_restore_both",
    "random",
    "random_restore_A",
    "random_restore_L19",
    "random_restore_both",
)
RESTORE_A = {
    "restore_A",
    "restore_both",
    "learned_restore_A",
    "learned_restore_both",
    "random_restore_A",
    "random_restore_both",
}
RESTORE_L19 = {
    "restore_L19",
    "restore_both",
    "learned_restore_L19",
    "learned_restore_both",
    "random_restore_L19",
    "random_restore_both",
}
REMOVE_B = {"remove_B", "restore_A", "restore_L19", "restore_both", "restore_L22_V", "remove_B_A"}


def component_replacement(output, change, direction):
    """Change a rank-one scalar while retaining the native output remainder."""
    return output + (change[:, None] * direction).to(output.dtype)


def source_modules(model):
    layers = model.model.layers
    return {
        "G": layers[14].mlp.gate_proj,
        "U": layers[14].mlp.up_proj,
        "B": layers[14].mlp.down_proj,
        "X": layers[15].mlp.gate_proj,
        "A": layers[15].mlp.down_proj,
        "V": layers[16].self_attn.v_proj,
    }


@torch.no_grad()
def trace_ab(model, record, factors, active, seed):
    """Run one batched prompt, permitting the source span to recompute between decoder blocks."""
    layers = model.model.layers
    src, q = record["source"], record["positions"]["query"]
    if not src or not 0 <= src[0] <= src[-1] < q < len(record["ids"]) or len(layers) <= 22:
        raise ValueError("invalid native AB source/query span")
    positions = {k: i for i, k in enumerate(ARMS)}
    device = next(model.parameters()).device
    source = src[-1]
    ids = torch.tensor(record["ids"], device=device).expand(len(ARMS), -1).contiguous()
    mask = torch.ones(ids.shape[1], dtype=torch.bool, device=device)
    mask[src] = False
    measured, projection, added = {}, {}, {}
    b_norm = None

    def before_component(key):
        u, v = factors[COMPONENTS[key].matrix]
        index = COMPONENTS[key].feature
        v = v[index].float()

        def read(_module, args):
            x = args[0][:, source].float()
            p = x @ v
            projection[key] = p
            if key == "A":
                measured["L15_down_input"] = x.cpu()

        return read

    def edit_component(key):
        u, _ = factors[COMPONENTS[key].matrix]
        write = u[COMPONENTS[key].feature].float()

        def edit(_module, _args, out):
            nonlocal b_norm
            row = out[:, source]
            e = projection[key] if active[key] else torch.zeros_like(projection[key])
            delta = torch.zeros_like(e)
            if key == "B":
                for name in REMOVE_B:
                    delta[positions[name]] = -e[positions[name]]
                b_norm = (delta[positions["remove_B"]] * write).norm()
            else:
                delta[positions[f"remove_{key}"]] = -e[positions[f"remove_{key}"]]
            if key == "A":
                delta[positions["remove_B_A"]] = -e[positions["remove_B_A"]]
                for name in RESTORE_A:
                    loc = positions[name]
                    delta[loc] = e[0] - e[loc]
            y = out.clone()
            y[:, source] = component_replacement(row, delta, write)
            added[key] = (y[:, source] - row).norm(dim=-1).cpu()
            measured[key] = torch.stack((projection[key], e, e + delta), dim=-1).cpu()
            if key == "B":
                peer_u, peer_v = factors[COMPONENTS["C"].matrix]
                peer_i = COMPONENTS["C"].feature
                peer = row[0].new_zeros(row.shape[-1])
                if active["C"]:
                    peer_e = _args[0][0, source].float() @ peer_v[peer_i].float()
                    peer = -peer_e * peer_u[peer_i].float()
                generator = torch.Generator(device=device).manual_seed(seed)
                noise = torch.randn(write.shape, device=device, generator=generator)
                for prefix, direction in (("learned", peer), ("random", noise)):
                    if direction.norm() > 0:
                        direction = direction * (b_norm / direction.norm())
                    for name in ARMS:
                        if name.startswith(prefix):
                            index = positions[name]
                            y[index, source] += direction.to(y.dtype)
                measured["L14_write"] = y[:, source].cpu()
                added[key] = (y[:, source] - row).norm(dim=-1).cpu()
            return y

        return edit

    def clamp(index):
        def hook(_module, _args, output):
            x = output[0] if isinstance(output, tuple) else output
            y = x.clone()
            y[:, mask] = x[0, mask]
            measured[f"L{index:02d}_residual"] = y[:, source].cpu()
            return (y, *output[1:]) if isinstance(output, tuple) else y

        return hook

    def restore_l19(_module, args, output):
        y = output.clone()
        for arm in RESTORE_L19:
            y[positions[arm], source] = output[0, source]
        measured["L19_mlp_input"] = args[0][:, source].cpu()
        measured["L19_mlp_output"] = y[:, source].cpu()
        return y

    def finish(_module, args, output):
        attn = layers[22].self_attn
        y = output.reshape(len(ARMS), ids.shape[1], -1, attn.head_dim).clone()
        kv = 1 // (attn.config.num_attention_heads // y.shape[2])
        y[positions["restore_L22_V"], src] = y[0, src]
        if float((y[:, mask] - y[0, mask]).abs().max()) > 1e-5:
            raise ValueError("off-span native L22 V changed")
        measured["v_input"] = args[0][:, src].cpu()
        measured["value"] = y[:, src, kv].cpu()
        raise _BoundaryReached

    with ExitStack() as stack:
        for key, module in source_modules(model).items():
            stack.callback(module.register_forward_pre_hook(before_component(key)).remove)
            stack.callback(module.register_forward_hook(edit_component(key)).remove)
        for index in range(14, 22):
            stack.callback(layers[index].register_forward_hook(clamp(index)).remove)
        stack.callback(layers[19].mlp.register_forward_hook(restore_l19).remove)
        stack.callback(layers[22].self_attn.v_proj.register_forward_hook(finish).remove)
        try:
            model(input_ids=ids, use_cache=False, logits_to_keep=1, return_dict=True)
        except _BoundaryReached:
            pass
        else:
            raise RuntimeError("native AB replay missed the L22 boundary")
    for key, x in measured.items():
        if not torch.equal(x[0], x[1]):
            raise ValueError(f"same-batch no-op differs for {key}")
    return measured, added
