"""Interchange selected rank-one writes inside a native gated MLP."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from aspd.multimodel.posthoc.endpoint_binding import coefficient_change
from aspd.multimodel.posthoc.interval_isolation import MLPBoundary, RankOne


def ungated_read(factor: RankOne, x: Tensor) -> Tensor:
    return x.double() @ factor.read.double()


@dataclass(frozen=True)
class BranchResponse:
    delta: float
    gate_applied_norm: float
    up_applied_norm: float
    hidden_delta_norm: float
    down_write_delta_norm: float


@torch.no_grad()
def replay_branches(
    clean: MLPBoundary,
    activation: Callable[[Tensor], Tensor],
    down: RankOne,
    gate_delta: Tensor,
    up_delta: Tensor,
) -> BranchResponse:
    """Keep external writes and reconstruction remainder at the clean boundary."""
    clean.require_parity(activation)
    if gate_delta.shape != clean.gate.shape or up_delta.shape != clean.up.shape:
        raise ValueError("Wrong branch write dimensions")
    # Insert the two selected writes into the clean native projection totals.
    gate = (clean.gate.double() + gate_delta.double()).to(clean.gate)
    up = (clean.up.double() + up_delta.double()).to(clean.up)
    hidden = activation(gate) * up
    delta = coefficient_change(down, clean.hidden, hidden)
    native_output = (clean.output.double() + delta * down.write.double()).to(clean.output)
    return BranchResponse(
        delta=float(delta),
        gate_applied_norm=float((gate.double() - clean.gate.double()).norm()),
        up_applied_norm=float((up.double() - clean.up.double()).norm()),
        hidden_delta_norm=float((hidden.double() - clean.hidden.double()).norm()),
        down_write_delta_norm=float((native_output.double() - clean.output.double()).norm()),
    )


def matched_direction(delta: Tensor, *, seed: int) -> Tensor:
    """Provide a same-norm control orthogonal to the proposed write."""
    direction = delta.double()
    norm = direction.norm()
    if norm == 0:
        return torch.zeros_like(direction)
    unit = direction / norm
    generator = torch.Generator(device=delta.device).manual_seed(seed)
    noise = torch.randn(delta.shape, generator=generator, device=delta.device, dtype=torch.float64)
    noise -= (noise @ unit) * unit
    length = noise.norm()
    if length == 0:
        raise ValueError("Matched-norm orthogonal control requires a nondegenerate write space")
    return noise * (norm / length)
