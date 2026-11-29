"""Receiver-local native attention replay for Experiment B."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class AttentionSlice:
    """Native, masked, post-softmax weights and the physical value projection."""

    weights: Tensor  # [heads, queries, keys]
    values: Tensor  # [kv_heads, keys, head_dim]
    head_output: Tensor  # [queries, heads, head_dim], input to the output projection

    def reconstructed(self) -> Tensor:
        if (
            self.weights.ndim != 3
            or self.values.ndim != 3
            or self.weights.shape[0] % self.values.shape[0]
            or self.weights.shape[-1] != self.values.shape[-2]
        ):
            raise ValueError("attention and grouped-query value layout do not match")
        heads = self.weights.shape[0]
        expanded = self.values.repeat_interleave(heads // self.values.shape[0], dim=0)
        return (self.weights @ expanded).transpose(0, 1)

    def verify(self) -> float:
        value = self.reconstructed()
        if value.shape != self.head_output.shape or not bool(value.isfinite().all()):
            raise ValueError("native attention output has an invalid shape or nonfinite values")
        if not torch.equal(value, self.head_output):
            # GEMM kernels can differ with shape. Record the discrepancy and demand
            # FP32-equivalent rounding to at most one native floating-point step.
            reference = self.head_output
            direction = torch.where(value >= reference, torch.full_like(value, float("inf")),
                                    torch.full_like(value, -float("inf")))
            ulp = (torch.nextafter(reference, direction).float() - reference.float()).abs()
            if bool(((value.float() - reference.float()).abs() > ulp).any()):
                raise ValueError("native P@V reconstruction exceeds one rounding step")
        return float((value.float() - self.head_output.float()).abs().max())

    def message(self, head: int, receiver: int, sources: tuple[int, ...]):
        """Return clean message, clean probability mass, and the frozen recipient slot."""
        if not sources or len(set(sources)) != len(sources) or min(sources) < 0 or max(sources) > receiver:
            raise ValueError("message sources must be distinct causal token positions")
        weights = self.weights[head, receiver, list(sources)].float()
        kv = head // (self.weights.shape[0] // self.values.shape[0])
        values = self.values[kv, list(sources)].float()
        return weights @ values, float(weights.sum()), self.head_output[receiver, head]

    def substitute(self, head, receiver, sources, donor=None, *, strength=1.0):
        """Replace one weighted source-span message while clamping all others.

        When a donor is supplied, its within-span weighted value is rescaled by
        the clean recipient's span mass. This handles unequal tokenizer spans.
        Q, K, the recipient softmax row, and the donor source states stay clean.
        """
        clean, mass, baseline = self.message(head, receiver, sources)
        replacement = torch.zeros_like(clean)
        if donor is not None:
            vector, donor_mass = donor
            if not torch.isfinite(vector).all() or donor_mass <= 0:
                raise ValueError("donor message has no finite positive support")
            replacement = vector * (mass / donor_mass)
        return (baseline.float() + strength * (replacement - clean)).to(baseline.dtype)
