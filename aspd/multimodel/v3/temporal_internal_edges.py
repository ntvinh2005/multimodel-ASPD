"""Receiver-local internal interventions on explicitly supported Experiment B boundaries."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from aspd.multimodel.posthoc.ids import ComponentId, MatrixId


@dataclass(frozen=True)
class InternalReadout:
    """A node's scalar response function under the separately verified clean boundary."""

    key: str
    clean: float
    sigma: float
    read: Callable[[Mapping[str, float]], float]


def internal_responses(
    nodes: Sequence[InternalReadout],
    edges: Sequence[tuple[str, str]],
    *,
    replacements: Mapping[tuple[str, str], float] | None = None,
    epsilon: float = 1e-8,
    atol: float = 1e-6,
    rtol: float = 1e-6,
):
    """Replay each edge alone in a declared DAG, with one receiver's incoming message patched."""
    by_key = {n.key: n for n in nodes}
    order = {n.key: i for i, n in enumerate(nodes)}
    if not nodes or len(order) != len(nodes) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("invalid circuit boundary or response epsilon")
    if any(not math.isfinite(n.clean) or not math.isfinite(n.sigma) or n.sigma <= 0 for n in nodes):
        raise ValueError("provide finite clean coefficients and positive independent scales")
    parents = {n.key: [] for n in nodes}
    if len(set(edges)) != len(edges) or any(u not in order or v not in order or order[u] >= order[v] for u, v in edges):
        raise ValueError("edges must be unique and follow the declared computational order")
    for u, v in edges:
        parents[v].append(u)
    replacements = replacements or {}
    if set(replacements) - set(edges) or any(not math.isfinite(x) for x in replacements.values()):
        raise ValueError("a replacement must be finite and target a declared edge")

    def replay(selected=None):
        values = {}
        for node in nodes:
            incoming = {u: values[u] for u in parents[node.key]}
            if selected is not None and node.key == selected[1]:
                incoming[selected[0]] = replacements.get(selected, 0.0)
            values[node.key] = float(node.read(incoming))
            if not math.isfinite(values[node.key]):
                raise ValueError(f"nonfinite node response for {node.key}")
        return values

    clean = replay()
    for key, value in clean.items():
        if not math.isclose(value, by_key[key].clean, abs_tol=atol, rel_tol=rtol):
            raise ValueError(f"no-intervention replay does not reproduce clean value at {key}")

    rows = []
    for edge in edges:
        patched = replay(edge)
        for key, value in patched.items():
            # Subtract the clamped clean replay. Report its discrepancy from the native cache.
            delta = value - clean[key]
            if order[key] < order[edge[1]] and delta != 0:
                raise ValueError(f"edge intervention changed a node before its receiver at {key}")
            rows.append({
                "source": edge[0], "receiver": edge[1], "target": key,
                "target_kind": "receiver" if key == edge[1] else "other_internal_node",
                "clean": clean[key], "cached_clean": by_key[key].clean, "patched": value, "delta": delta,
                "sigma": by_key[key].sigma, "response": delta / (by_key[key].sigma + epsilon),
            })
    return rows


@dataclass(frozen=True)
class MLPMessage:
    """One frozen-support rank-one Gate or Up contribution at the receiver's native token."""

    projection: str
    clean_coefficient: float
    write_vector: Tensor
    gate_active: bool


def gated_mlp_readout(
    *,
    gate_clean: Tensor,
    up_clean: Tensor,
    down_input_clean: Tensor,
    activation: Callable[[Tensor], Tensor],
    read_vector: Tensor,
    gate_active: bool,
    messages: Mapping[str, MLPMessage],
    atol: float,
    rtol: float,
):
    """Construct the exact local Down reading under a frozen Gate/Up boundary.

    All tensors come from the same native model, layer, input and anchor. Gate and Up
    outputs retain the clean undecomposed remainder. Each recipient sees independent
    copies of its input projections. This adapter supports the native gated MLP only
    after its intermediate output matches the captured native Down input.
    """
    if not (gate_clean.ndim == 1 and gate_clean.shape == up_clean.shape == read_vector.shape == down_input_clean.shape):
        raise ValueError("local gated-MLP tensors have incompatible native dimensions")
    if any((m.projection not in ("gate", "up") or m.write_vector.shape != gate_clean.shape
            or not math.isfinite(m.clean_coefficient) or (not m.gate_active and m.clean_coefficient != 0))
           for m in messages.values()):
        raise ValueError("invalid local native MLP source message")
    if not torch.allclose(activation(gate_clean) * up_clean, down_input_clean, atol=atol, rtol=rtol):
        raise ValueError("native gated-MLP bridge fails clean intermediate parity")

    def read(incoming):
        if incoming.keys() != messages.keys():
            raise ValueError("incoming messages differ from the declared receiver boundary")
        gate, up = torch.zeros_like(gate_clean, dtype=torch.float32), torch.zeros_like(up_clean, dtype=torch.float32)
        for key, value in incoming.items():
            message = messages[key]
            if message.gate_active:
                delta = (value - message.clean_coefficient) * message.write_vector.float()
                (gate if message.projection == "gate" else up).add_(delta)
        a = gate_clean + gate.to(gate_clean.dtype)
        b = up_clean + up.to(up_clean.dtype)
        if not gate_active:
            return 0.0
        return float(torch.dot((activation(a) * b).float(), read_vector.float()))

    return read


def same_layer_mlp_responses(
    components: Sequence[ComponentId],
    edges: Sequence[tuple[ComponentId, ComponentId]],
    *,
    captures: Mapping[MatrixId, tuple[Tensor, Tensor]],
    factors: Mapping[MatrixId, tuple[Tensor, Tensor]],
    support: Mapping[str, Tensor],
    scales: Mapping[ComponentId, float],
    activation: Callable[[Tensor], Tensor],
    atol: float,
    rtol: float,
):
    """Use one anchor of native capture_matrix_io output for a verified MLP boundary."""
    if not components or len({(c.model, c.matrix.layer) for c in components}) != 1:
        raise ValueError("native isolation currently requires one same-layer gated MLP")
    model, layer = components[0].model, components[0].matrix.layer
    gate, up, down = (MatrixId(model, layer, name) for name in ("mlp_gate", "mlp_up", "mlp_down"))
    if set(captures) != {gate, up, down} or any(x.shape[0] != 1 or y.shape[0] != 1 for x, y in captures.values()):
        raise ValueError("native isolation requires Gate, Up and Down captures at exactly one anchor")
    if any(c.matrix not in (gate, up, down) or c.feature < 0 for c in components):
        raise ValueError("native isolation does not cover this component matrix")
    members = set(components)
    if any(u not in members or v not in members or u.matrix not in (gate, up) or v.matrix != down for u, v in edges):
        raise ValueError("native isolation currently covers only Gate/Up to Down edges")
    if support["mid"].ndim != 2 or support["mid"].shape[0] != 1 or support["mid"].dtype != torch.bool:
        raise ValueError("native isolation requires one frozen binary MID support row")
    active = {c: bool(support["mid"][0, c.feature]) for c in components}
    clean = {}
    for c in components:
        x = captures[c.matrix][0][0].float()
        v = factors[c.matrix][1][c.feature].float()
        clean[c] = float(torch.dot(x, v)) if active[c] else 0.0

    def capture_value(value):
        return lambda _incoming: value

    nodes = []
    for target in sorted(components, key=lambda c: (c.matrix.order, c.key)):
        if target.matrix == down:
            messages = {
                u.key: MLPMessage("gate" if u.matrix == gate else "up", clean[u],
                                  factors[u.matrix][0][u.feature], active[u])
                for u, v in edges if v == target
            }
            read = gated_mlp_readout(
                gate_clean=captures[gate][1][0], up_clean=captures[up][1][0],
                down_input_clean=captures[down][0][0], activation=activation,
                read_vector=factors[down][1][target.feature], gate_active=active[target],
                messages=messages, atol=atol, rtol=rtol,
            )
        else:
            read = capture_value(clean[target])
        nodes.append(InternalReadout(target.key, clean[target], scales[target], read))
    return internal_responses(nodes, [(u.key, v.key) for u, v in edges], atol=atol, rtol=rtol)
