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


def coefficient_change_parts(read_recipient, read_donor, gate_recipient, gate_donor):
    """Exact split of a coefficient change into gate, native read and interaction."""
    gate_change = gate_donor.float() - gate_recipient.float()
    read_change = read_donor - read_recipient
    return dict(gate_only=gate_change * read_recipient,
                native_read_only=gate_recipient * read_change,
                interaction=gate_change * read_change,
                total=gate_donor * read_donor - gate_recipient * read_recipient)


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


def group_edit(comps, model, site_of, gates, features_by_site, *, mode="ablate",
               control_features=None, random_vectors=None, donor_coefficients=None):
    """Whole-context native intervention on a function-selected component group.

    Counterfactual clamping sets the group's coefficients to the clean donor's
    coefficients. All recipient gates stay frozen; later native activations are
    recomputed. Learned reconstruction biases are never part of these edits.
    """
    if mode not in {"ablate", "learned_control", "norm_control", "random_control", "clamp"}:
        raise ValueError(mode)

    def edit(matrix, x, output):
        site = site_of[matrix[1]]
        selected = features_by_site.get(site, [])
        if not selected:
            return None
        key = f"{model}|{matrix[0]}|{matrix[1]}"
        gate = gates[site][..., selected]
        U = comps.unit_u(key)[selected]
        V = comps.V[key][selected]
        current_coeff = (x.float() @ V.T) * gate
        target = current_coeff @ U
        if mode == "ablate":
            delta = target
        elif mode == "clamp":
            delta = target - donor_coefficients[matrix] @ U
        elif mode == "random_control":
            direction = random_vectors[matrix]
            delta = target.norm(dim=-1, keepdim=True) * direction
        else:
            others = control_features[site]
            replacement = ((x.float() @ comps.V[key][others].T) * gate) @ comps.unit_u(key)[others]
            if mode == "norm_control":
                norm = replacement.norm(dim=-1, keepdim=True)
                replacement = replacement * target.norm(dim=-1, keepdim=True) / norm.clamp_min(1e-12)
            delta = replacement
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


def matrix_stage(matrix):
    """Partial execution order: parallel q/k/v and gate/up share a stage."""
    stages = {"q_proj": 0, "k_proj": 0, "v_proj": 0, "o_proj": 1,
              "gate_proj": 2, "up_proj": 2, "down_proj": 3}
    return 4 * matrix[0] + stages[matrix[1]]


def context_parents(tap, comps, gates, downstream, feature_a, tokens, target_token):
    """All upstream E(b->a) scores in one backward pass, without a same-token restriction.

    Returns [input, source token, feature] for each earlier physical matrix.
    The computational component is a physical rank-one operator acting on the
    complete context; summing source-token scores gives its contextual edge.
    This is a first-order score. It is not a finite ablation or mediation result.
    """
    earlier = [j for j in tap.mats if matrix_stage(j) < matrix_stage(downstream)]
    probes, inputs = {}, {}
    old_edit, old_want = tap.edit, tap.want_xy
    tap.edit, tap.want_xy = None, False

    def hook(matrix):
        def write(_mod, args, output):
            inputs[matrix] = args[0].detach()
            probe = torch.zeros_like(output, requires_grad=True)
            probes[matrix] = probe
            return output + probe
        return write

    def read(_mod, args):
        inputs[downstream] = args[0]

    try:
        with torch.enable_grad():
            handles = [module_for(tap, j).register_forward_hook(hook(j)) for j in earlier]
            handles.append(module_for(tap, downstream).register_forward_pre_hook(read))
            with hooks(handles):
                tap.net(input_ids=tokens, use_cache=False)
                key = f"{tap.n}|{downstream[0]}|{downstream[1]}"
                gate = gates[tap.site_of[downstream[1]]][:, target_token, feature_a]
                ea = gate * (inputs[downstream][:, target_token].float() @ comps.V[key][feature_a].detach())
                grads = torch.autograd.grad(ea.sum(), [probes[j] for j in earlier], allow_unused=True) if earlier and ea.requires_grad else [None] * len(earlier)
                result = {}
                for matrix, grad in zip(earlier, grads, strict=True):
                    key = f"{tap.n}|{matrix[0]}|{matrix[1]}"
                    read_b = inputs[matrix].float() @ comps.V[key].detach().T
                    eb = read_b * gates[tap.site_of[matrix[1]]]
                    result[matrix] = (torch.zeros_like(eb) if grad is None else
                                      eb * (grad.float() @ comps.unit_u(key).detach().T)).detach()
        return result
    finally:
        tap.edit, tap.want_xy = old_edit, old_want


def node_edit(comps, model, site_of, gates, nodes):
    """Native edits to explicit (matrix, feature) nodes over the whole context.

    Each entry is (matrix, feature, mode, value). Modes are ablate, clamp and
    restore_random. Clamp sets e to a supplied clean/donor coefficient tensor.
    restore_random adds the same magnitude as that restoration in a supplied
    unrelated unit direction. No dictionary bias or other matrix is changed.
    """
    def edit(matrix, x, output):
        delta = torch.zeros_like(output)
        for selected_matrix, feature, mode, value in nodes:
            if matrix != selected_matrix:
                continue
            key = f"{model}|{matrix[0]}|{matrix[1]}"
            coeff = (x.float() @ comps.V[key][feature]) * gates[site_of[matrix[1]]][..., feature]
            u = comps.unit_u(key)[feature]
            if mode == "ablate":
                change = -coeff[..., None] * u
            elif mode == "clamp":
                change = (value - coeff)[..., None] * u
            elif mode == "restore_random":
                target, direction = value
                change = (target - coeff).abs()[..., None] * direction
            else:
                raise ValueError(mode)
            delta = delta + change.to(output.dtype)
        return output + delta
    return edit
