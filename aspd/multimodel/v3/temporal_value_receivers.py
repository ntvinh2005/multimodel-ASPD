"""Conditional, receiver-specific ASPD value-to-output component interventions."""

from __future__ import annotations

import torch
from torch import Tensor

from aspd.multimodel.v3.temporal_attention_edges import AttentionSlice


def isolated_value_receiver(
    native: AttentionSlice,
    source: int,
    receiver: int,
    coefficients: Tensor,
    writes: Tensor,
    readers: Tensor,
    target_support: Tensor,
    *,
    strength: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Return clean O coefficients and per-V-removal changes, with Q/K fixed.

    Rows of writes are the physical KV projection's rank-one write factors.
    Readers span the concatenated query heads at the native O projection.
    Each row of the returned changes is a separate intervention. Removing a
    value addend changes only its transmission to the designated O receiver.
    """

    heads, keys = native.weights.shape[0], native.weights.shape[-1]
    kv, _, width = native.values.shape
    if not 0 <= source <= receiver < keys:
        raise ValueError("value edge must connect causal native token positions")
    if (
        heads % kv
        or writes.shape != (coefficients.numel(), kv * width)
        or readers.ndim != 2
        or readers.shape != (target_support.numel(), heads * width)
        or target_support.dtype != torch.bool
        or target_support.ndim != 1
        or coefficients.ndim != 1
    ):
        raise ValueError("rank-one factors do not match the physical/native head layout")

    device = native.weights.device
    head_weights = native.weights[:, receiver, source].float()
    value_delta = -strength * coefficients.to(device).float()[:, None] * writes.to(device).float()
    head_delta = value_delta.reshape(-1, kv, width).repeat_interleave(heads // kv, dim=1)
    receiver_delta = (head_delta * head_weights[None, :, None]).flatten(1)
    read = readers.to(device).float() * target_support.to(device)[:, None]
    clean = read @ native.head_output[receiver].flatten().float()
    return clean, receiver_delta @ read.T
