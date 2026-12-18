"""Parameter delta reconstruction for the two physically aligned Experiment D owners."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite, sqrt

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn.functional import linear

from aspd.multimodel.batch_topk import SparseCode, batch_topk
from aspd.multimodel.config import SparsitySpec
from aspd.multimodel.v3.experiment_d_diff import error_sums
from aspd.multimodel.v3.hooks import logical_weight_bias
from aspd.multimodel.v3.sparse_support import SparseSupport

ARMS = ("DA0", "DA1", "DA2", "DA3")
SITES = ("pre", "mid")
DELTA_ENERGY_FLOOR = 1e-12
DELTA_EPSILON = 1e-12
DELTA_GRADIENT_FRACTION = 0.1


def select_partition(firings: list[int], contributions: list[float]) -> tuple[int, ...]:
    """Choose exactly one index per four within frequency strata and contribution quartets.

    Preserve physical indices. The caller supplies only calibration measurements. Ties have a
    fixed ordering, including the many inactive or never selected indices that can tie at zero.
    """
    size = len(firings)
    if size == 0 or size % 4 or len(contributions) != size:
        raise ValueError("Partition needs complete calibration vectors at a capacity divisible by four")
    if any(value < 0 for value in firings) or any(
        not isfinite(value) or value < 0 for value in contributions
    ):
        raise ValueError("Invalid calibrated firing counts or physical contribution strengths")
    ordered = sorted(range(size), key=lambda i: (firings[i], i))
    width = max(4, size // 16 // 4 * 4)
    delta = []
    for start in range(0, size, width):
        strata = sorted(ordered[start:start + width], key=lambda i: (contributions[i], i))
        for offset in range(0, len(strata), 4):
            quartet = strata[offset:offset + 4]
            delta.append(quartet[(start // width + offset // 4) % 4])
    return tuple(sorted(delta))


@dataclass(frozen=True)
class Partition:
    shared: Tensor
    delta: Tensor
    is_delta: Tensor

    @classmethod
    def from_indices(
        cls, delta: tuple[int, ...], size: int, device: torch.device | str,
    ) -> Partition:
        if (
            not 0 < size or size % 4 or len(delta) != size // 4
            or any(type(index) is not int or not 0 <= index < size for index in delta)
            or tuple(sorted(set(delta))) != delta
        ):
            raise ValueError("Expected an ordered, unique 25% Delta index set")
        mask = torch.zeros(size, dtype=torch.bool, device=device)
        delta_indices = torch.tensor(delta, dtype=torch.long, device=device)
        mask[delta_indices] = True
        return cls((~mask).nonzero().flatten(), delta_indices, mask)


def dual_topk(
    scores: Tensor,
    valid: Tensor,
    spec: SparsitySpec,
    partition: Partition,
    *,
    materialize_n_selected: bool,
) -> SparseCode:
    """Apply the audited pool selector using a temporary index order."""
    if spec.diffing != "D0" or spec.top_k != 32:
        raise ValueError("Delta-ASPD Dual-K is defined for the original K=32 bank")
    order = torch.cat((partition.shared, partition.delta))
    config = SparsitySpec(
        n_features=spec.n_features,
        selection_score=spec.selection_score,
        diffing="D1",
        top_k=32,
        shared_fraction=0.75,
        top_k_shared=24,
        top_k_exclusive=8,
        pool_tokens=spec.pool_tokens,
    )
    ordered = batch_topk(
        scores.index_select(-1, order), valid, config, materialize_n_selected=materialize_n_selected,
    )
    values = torch.zeros_like(scores).index_copy(-1, order, ordered.values)
    return SparseCode(values, values > 0, scores, ordered.n_selected)


def restrict_support(support: SparseSupport, allowed: Tensor) -> SparseSupport:
    mask = allowed[support.feature]
    positions = support.position[mask]
    counts = torch.bincount(positions, minlength=support.crow_indices.numel() - 1)
    return replace(
        support,
        position=positions,
        feature=support.feature[mask],
        coefficient=support.coefficient[mask],
        crow_indices=torch.cat((support.crow_indices[:1], counts.cumsum(0))),
    )


def joint_delta(local_prediction: Tensor, rank: int) -> Tensor:
    """Send the signed forward value and retain exactly the owner-local signed derivative."""
    if not dist.is_initialized() or dist.get_world_size() != 2 or dist.get_rank() != rank:
        raise RuntimeError("Parameter delta requires Gemma and Meditron in two owner ranks")
    signed = local_prediction if rank == 1 else -local_prediction
    value = signed.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value + (signed - signed.detach())


def delta_loss(prediction: Tensor, target: Tensor, valid: Tensor, energy: float) -> Tensor:
    if not isfinite(energy) or energy <= DELTA_ENERGY_FLOOR:
        raise ValueError("Numerically unresolved parameter delta energy")
    residual = prediction.float() - target.detach().float()
    per_anchor = residual.square().sum(dim=-1)
    return (per_anchor * valid).sum() / (valid.sum() * (energy + DELTA_EPSILON))


def calibrated_coefficient(internal_squared: float, delta_squared: float) -> float:
    if not all(isfinite(value) and value > 0 for value in (internal_squared, delta_squared)):
        raise ValueError("Both calibration gradient norms must be finite and resolved")
    coefficient = DELTA_GRADIENT_FRACTION * sqrt(internal_squared / delta_squared)
    if not isfinite(coefficient) or coefficient <= 0:
        raise ValueError("Calibrated coefficient is out of range")
    return coefficient


def reconstruction_metrics(sums: dict[str, float]) -> dict[str, float | None]:
    native = sums["native_squared_norm"]
    predicted = sums["reconstructed_squared_norm"]
    return {
        "r_delta": sums["error_squared_norm"] / native if native > 0 else None,
        "cosine": sums["inner_product"] / sqrt(native * predicted)
        if native > 0 and predicted > 0 else None,
        "norm_ratio": sqrt(predicted / native) if native > 0 else None,
    }


def partition_error_sums(native: Tensor, shared: Tensor, delta: Tensor) -> dict:
    return {
        "shared": error_sums(native, shared),
        "delta": error_sums(native, delta),
        "full": error_sums(native, shared + delta),
        "shared_delta_cross_term": float(2 * (shared.double() * delta.double()).sum()),
    }


class DeltaOperators:
    """Weight-difference and sparse action replay under exact common native inputs."""

    def __init__(self, owner, native, *, model_order=("gemma", "meditron")) -> None:
        self.owner = owner
        self.rank = dist.get_rank()
        if (
            dist.get_world_size() != 2 or len(set(model_order)) != 2
            or owner.model_order != tuple(model_order)
        ):
            raise ValueError("Delta-ASPD expects the registered reference and target owners")
        self.records = {
            key.split(".", 1)[1]: (key, "pre" if t.grounding_kind == "residual_pre" else "mid", t)
            for key, t in owner.targets.items()
        }
        order = [(suffix, site, t.d_in, t.d_out) for suffix, (_, site, t) in self.records.items()]
        peers = [None, None]
        dist.all_gather_object(peers, order)
        if peers[0] != peers[1]:
            raise ValueError("Physical matrix order, bank or shape mismatch across owners")
        self.weights = {}
        with torch.no_grad():
            for suffix, (_, _, target) in self.records.items():
                local, bias, _ = logical_weight_bias(native, target)
                if bias is not None or local.requires_grad:
                    raise ValueError("Expected a frozen, bias-free native matrix")
                reference = local.contiguous().clone()
                dist.broadcast(reference, src=0)
                target_weight = local.contiguous().clone()
                dist.broadcast(target_weight, src=1)
                # Subtract source parameters before the matmul to avoid cancellation in outputs.
                self.weights[suffix] = target_weight.float() - reference.float()

    def common_input(self, capture, key: str, ref_rank: int) -> Tensor:
        if ref_rank not in (0, 1):
            raise ValueError("Expected an explicit common-input owner rank")
        x = capture.matrix_inputs[key].detach().float().contiguous().clone()
        dist.broadcast(x, src=ref_rank)
        return x

    def prediction(
        self, key: str, x: Tensor, valid: Tensor, support: SparseSupport, code: Tensor,
    ) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            local = self.owner.matrix_bank.reconstruct(
                key, x, code.detach(), valid, code_semantics="binary_support",
                support=support, compute_dtype=torch.float32, sparse_backend="indexed",
            )
            return joint_delta(local, self.rank)

    def terms_metadata(self, energies):
        if set(energies) != set(self.records) or any(
            not isfinite(value) or value < 0 for value in energies.values()
        ):
            raise ValueError("Delta scales must cover exactly the qualified logical matrices")
        counts = Counter(
            site for suffix, (_, site, _) in self.records.items()
            if energies[suffix] > DELTA_ENERGY_FLOOR
        )
        if not all(counts[site] for site in SITES):
            raise ValueError("Both banks need resolved calibration targets")
        return [
            (key, site, suffix, 0.5 / counts[site])
            for suffix, (key, site, _) in self.records.items()
            if energies[suffix] > DELTA_ENERGY_FLOOR
        ]

    def matrix_loss(self, suffix, capture, support, code, energy):
        key, _, _ = self.records[suffix]
        x = self.common_input(capture, key, ref_rank=0)
        valid = capture.valid_anchors
        with torch.autocast(device_type=x.device.type, enabled=False):
            target = linear(x, self.weights[suffix])
            predicted = self.prediction(key, x, valid, support, code)
            return delta_loss(predicted, target, valid, energy)

    def terms(self, capture, full_support, code, energies, partitions=None):
        support = full_support if partitions is None else {
            site: restrict_support(full_support[site], partitions[site].is_delta) for site in SITES
        }
        for key, site, suffix, coefficient in self.terms_metadata(energies):
            value = self.matrix_loss(suffix, capture, support[site], code[site], energies[suffix])
            yield key, site, value, coefficient


@torch.no_grad()
def partition_diagnostics(gate, scores: Tensor, selected: Tensor, valid: Tensor) -> dict[str, float]:
    """Read per-group statistics using the same realized positive supports as reconstruction."""
    partition = gate.partition
    assert partition is not None and gate.partition_thresholds is not None
    metrics = {}
    for index, (label, group) in enumerate((("shared", partition.shared), ("delta", partition.delta))):
        positive = selected[valid].index_select(-1, group) > 0
        counts = positive.sum(dim=0).float().sort(descending=True).values
        total = float(counts.sum())
        probabilities = counts[counts > 0] / total if total else counts[:0]
        effective = float((-probabilities * probabilities.log()).sum().exp()) if total else 0.0
        capacity = group.numel()
        items = {
            "capacity": capacity,
            "effective_size": effective,
            "effective_fraction": effective / capacity,
            "top_1_share": float(counts[: (capacity + 99) // 100].sum()) / total if total else 0.0,
            "top_10_share": float(counts[: (capacity + 9) // 10].sum()) / total if total else 0.0,
            "positive_candidates_per_anchor": float(
                (scores[valid].index_select(-1, group) > 0).sum(-1).float().mean()
            ),
            "positive_selections_per_anchor": float(positive.sum(-1).float().mean()),
            "recently_dead_fraction": float(gate.dead_features[group].float().mean()),
            "threshold_ema": float(gate.partition_thresholds[index]),
        }
        metrics.update({f"partition/{label}/{key}": value for key, value in items.items()})
    return metrics
