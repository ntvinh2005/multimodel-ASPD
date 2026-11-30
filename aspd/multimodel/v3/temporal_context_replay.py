"""Receiver-local ASPD replay with a declared residual-mediated boundary."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass

import torch

from aspd.multimodel.posthoc.ids import ComponentId, MatrixId


@dataclass(frozen=True)
class Intervention:
    name: str
    source: ComponentId
    strength: float
    donor: float | None = None
    restore: bool = False
    norm_control_seed: int | None = None
    write_delta: torch.Tensor | None = None


class _BoundaryReached(Exception):
    """Stop the forward after the final receiver layer."""


@torch.no_grad()
def replay(model, specs, factors, ids, position, components, gates, interventions, mediator=None):
    """Measure one-position effects from native writes with clean binary support.

    Attention output and gated-MLP projection writes outside the declared edge
    stay clean. Only the mediator's changed rank-one output can propagate.
    Native norms and residual paths remain live at the target position.
    """
    if not interventions or not components:
        raise ValueError("replay requires interventions and receiver components")
    by_matrix = {spec.matrix: spec for spec in specs}
    model_key = components[0].model
    if any(c.model != model_key for c in (*components, *[a.source for a in interventions])):
        raise ValueError("replay is within-model only")
    if any(a.strength and not any(a.source.matrix.is_upstream_of(c.matrix) for c in components)
           for a in interventions):
        raise ValueError("intervention has no computationally downstream receiver")
    allow = {"o", "mlp_gate", "mlp_up", "mlp_down"}
    if any(a.source.matrix.matrix not in allow for a in interventions):
        raise ValueError("source must be an enabled native write")
    start = min(a.source.matrix.layer for a in interventions)
    end = max(c.matrix.layer for c in components)
    read = defaultdict(list)
    for c in {*components, *(a.source for a in interventions)}:
        read[c.matrix].append(c)
    if mediator:
        if mediator.matrix.matrix != "mlp_down" or mediator not in components:
            raise ValueError("mediation requires a measured Down rank-one component")
    # A fixed row arrangement exposes backend drift independently of the edits.
    batch = 1 + len(interventions)
    device = next(model.parameters()).device
    native_ids = torch.tensor([ids] * batch, device=device)
    values, requested, applied = {}, {}, {}
    site_state = {}
    native_mlp_receivers = {
        c.matrix.layer for c in components if c.matrix.matrix == "mlp_down"
    }
    boundary_max = 0.0

    def observe(matrix):
        def measure(_module, args):
            x = args[0][:, position].float()
            for c in read[matrix]:
                values[c] = x @ factors[matrix][1][c.feature].float()
        return measure

    def clamp_patch(matrix):
        spec = by_matrix[matrix]

        def edit(_module, _args, output):
            nonlocal boundary_max
            if not isinstance(output, torch.Tensor) or output.ndim != 3:
                raise ValueError("replay requires transformer projection tensors")
            first, last = spec.output_slice or (0, spec.d_out)
            # Copy only native matrix writes, not whole residual states.
            y = output[:1].expand_as(output).clone()
            for index, arm in enumerate(interventions, 1):
                base = output[0, position, first:last].float()
                delta = None
                if mediator is not None and matrix == mediator.matrix and not arm.restore:
                    if arm.source.matrix.is_upstream_of(matrix) and gates[mediator.gate]:
                        u = factors[matrix][0][mediator.feature].float()
                        delta = (values[mediator][index] - values[mediator][0]) * u
                if (
                    matrix.layer in native_mlp_receivers
                    and matrix.matrix in {"mlp_gate", "mlp_up"}
                    and arm.source.matrix.is_upstream_of(matrix)
                ):
                    # These whole projections are internal native operations on
                    # the Down receiver's input. The Down output is still clamped
                    # except for the explicitly admitted rank-one mediator.
                    delta = output[index, position, first:last].float() - base
                if arm.source.matrix == matrix:
                    source = arm.source
                    u = factors[matrix][0][source.feature].float()
                    clean = values[source][0] if gates[source.gate] else 0.0
                    target = 0.0 if arm.donor is None else arm.donor
                    if arm.write_delta is None:
                        delta = arm.strength * (target - clean) * u
                    else:
                        if arm.write_delta.shape != base.shape:
                            raise ValueError("requested direct write delta has the wrong shape")
                        delta = arm.strength * arm.write_delta
                    if arm.norm_control_seed is not None:
                        generator = torch.Generator(device=device).manual_seed(arm.norm_control_seed)
                        direction = torch.randn(u.shape, generator=generator, device=device)
                        delta = direction * (delta.norm() / direction.norm())
                    requested[arm.name] = float(delta.norm())
                if delta is not None:
                    y[index, position, first:last] = base + delta
                if arm.source.matrix == matrix:
                    applied[arm.name] = float((y[index, position, first:last].float() - base).norm())
            outside = y.clone()
            outside[:, position, first:last] = outside[0, position, first:last].clone()
            boundary_max = max(boundary_max, float((outside.float() - outside[0].float()).abs().max()))
            if mediator is not None and matrix == mediator.matrix:
                site_state["down_write_l2"] = (y[:, position].float() - y[0, position].float()).norm(dim=-1)
            return y
        return edit

    # All three frozen architectures use distinct O, Gate, Up and Down projections.
    clamp = {
        MatrixId(model_key, layer, name)
        for layer in range(start, end + 1)
        for name in allow
    }
    if any(by_matrix[c].output_slice is not None for c in clamp):
        raise ValueError("fused writes need a separately verified boundary")
    with ExitStack() as stack:
        for matrix in read:
            spec = by_matrix[matrix]
            module = model.get_submodule(spec.module_path)
            stack.callback(module.register_forward_pre_hook(observe(matrix)).remove)
        for matrix in clamp:
            module = model.get_submodule(by_matrix[matrix].module_path)
            stack.callback(module.register_forward_hook(clamp_patch(matrix)).remove)

        def stop(*_args):
            raise _BoundaryReached
        stack.callback(model.model.layers[end].register_forward_hook(stop).remove)
        try:
            model(input_ids=native_ids, use_cache=False, return_dict=True)
        except _BoundaryReached:
            pass
        else:
            raise RuntimeError("Experiment A replay missed the final receiver layer")

    if boundary_max != 0.0 or not set(components) <= values.keys():
        raise ValueError("Experiment A replay boundary was not reproduced")
    receiver_rows = {}
    for c in components:
        p = values[c]
        e = p if gates[c.gate] else torch.zeros_like(p)
        receiver_rows[c.key] = {
            "projection": p.tolist(), "coefficient": e.tolist(),
            "clean_active": bool(gates[c.gate]),
        }
    return {
        "arms": ["clean", *[arm.name for arm in interventions]],
        "receiver": receiver_rows,
        "requested_source_norm": requested, "realized_source_norm": applied,
        "outside_write_max_abs": boundary_max,
        **{key: value.tolist() for key, value in site_state.items()},
    }
