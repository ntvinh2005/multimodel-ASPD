"""Native-model interventions using the archived rank-one and frozen-gate equations."""
from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import torch


def legacy_modules(code: Path):
    """Load the exact archived implementation in an isolated analysis process."""
    code = code.resolve()
    sys.path.insert(0, str(code))
    try:
        pipeline = importlib.import_module("pipeline")
        evaluate = importlib.import_module("evaluate")
        if Path(pipeline.__file__).resolve().parent != code:
            raise RuntimeError("another pipeline module was already loaded")
        return pipeline, evaluate
    finally:
        sys.path.pop(0)


def module_for(tap, matrix):
    layer, name = matrix
    block = tap.net.model.layers[layer]
    return getattr(block.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else block.mlp, name)


def contribution(x, U, V, gate, features=None):
    """Sum g_i (v_i^T x) u_i with the archive's unit-write-vector convention.

    The component bias is deliberately absent: it belongs to full reconstruction,
    not to an individual component's native-output ablation.
    """
    u = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    if features is not None:
        features = torch.as_tensor(features, device=V.device, dtype=torch.long)
        u, V, gate = u[features], V[features], gate[..., features]
    return ((x.float() @ V.float().T) * gate.to(x.dtype)) @ u.float()


def matrix_edit(comps, model, site_of, gates, matrices, *, features=None, operation="replace"):
    """Edit only explicitly selected (layer, physical-matrix) pairs in one source model."""
    if operation not in {"replace", "ablate"}:
        raise ValueError(operation)
    matrices = frozenset(matrices)

    def edit(matrix, x, output):
        if matrix not in matrices:
            return None
        gate = gates[site_of[matrix[1]]]
        if operation == "replace":
            return comps.yhat(model, matrix, x.float(), gate.float()).to(output.dtype)
        key = f"{model}|{matrix[0]}|{matrix[1]}"
        delta = contribution(x, comps.U[key], comps.V[key], gate, features)
        return output - delta.to(output.dtype)

    return edit


@torch.no_grad()
def frozen_codes(world, enc, S0, x):
    rt, _, _, _ = world.states(x, S0)
    batch, tokens = x.shape
    return {p: enc[p].code({n: rt[n][p] for n in S0}).view(batch, tokens, -1)
            for p in world.sites}


@torch.no_grad()
def frozen_gates(world, enc, S0, x):
    return {p: code > 0 for p, code in frozen_codes(world, enc, S0, x).items()}


@contextmanager
def hooks(handles):
    try:
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


def sequence_edge(tap, comps, gates, upstream, downstream, feature_b, feature_a,
                  tokens, target_token, *, fraction=1.0, source_positions=None):
    """Archived E(b->a), resolved over the full sequence, plus its finite intervention.

    For each independent input, the downstream target is e_a at target_token.
    E[t] = <d e_a / d y_b[t], g_b[t](v_b^T x_b[t])u_b>. Gates are held fixed.
    Summing E over source positions is a first-order contextual edge, not an exact
    finite effect. Return both and do not conflate them.
    """
    if upstream == downstream:
        raise ValueError("an edge requires different physical matrices")
    model = tap.n
    kb = f"{model}|{upstream[0]}|{upstream[1]}"
    ka = f"{model}|{downstream[0]}|{downstream[1]}"
    gb = gates[tap.site_of[upstream[1]]][..., feature_b]
    ga = gates[tap.site_of[downstream[1]]][:, target_token, feature_a]
    ub = comps.unit_u(kb)[feature_b].detach()
    vb = comps.V[kb][feature_b].detach()
    va = comps.V[ka][feature_a].detach()
    mask = torch.ones_like(gb)
    if source_positions is not None:
        if any(p < 0 or p >= tokens.shape[1] for p in source_positions):
            raise ValueError("source position outside the complete token context")
        mask.zero_()
        mask[:, source_positions] = True
    stored = {}
    tap.edit, tap.want_xy = None, False

    def write(_module, args, output):
        delta = (args[0].float() @ vb) * gb * mask
        stored["delta"] = delta[..., None] * ub
        probe = torch.zeros_like(output, requires_grad=True)
        stored["probe"] = probe
        return output + probe

    def read(_module, args):
        stored["x_a"] = args[0]

    with torch.enable_grad():
        handles = [module_for(tap, upstream).register_forward_hook(write),
                   module_for(tap, downstream).register_forward_pre_hook(read)]
        with hooks(handles):
            tap.net(input_ids=tokens, use_cache=False)
            ea = ga * (stored["x_a"][:, target_token].float() @ va)
            grad = torch.autograd.grad(ea.sum(), stored["probe"], allow_unused=True)[0] if ea.requires_grad else None
            E = torch.zeros_like(gb, dtype=torch.float32) if grad is None else (grad * stored["delta"]).sum(-1)
            original = ea.detach()
    delta = stored["delta"].detach()
    with torch.no_grad():
        handles = [module_for(tap, upstream).register_forward_hook(
            lambda _m, _args, out: out - fraction * delta.to(out.dtype)),
            module_for(tap, downstream).register_forward_pre_hook(read)]
        with hooks(handles):
            tap.net(input_ids=tokens, use_cache=False)
            edited = ga * (stored["x_a"][:, target_token].float() @ va)
    return dict(first_order_by_token=E.detach(), first_order_context=E.sum(-1).detach(),
                finite_effect=original - edited.detach(), clean_coefficient=original,
                edited_coefficient=edited.detach(), fraction=fraction)
