"""V3 adapter around the audited ASPD BatchTopK implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from aspd.multimodel.batch_topk import SparseCode, batch_topk
from aspd.multimodel.config import SparsitySpec

if TYPE_CHECKING:
    from aspd.multimodel.v3.delta_aspd import Partition

ORIGINAL_ASPD_THRESHOLD_LR = 0.01
ORIGINAL_ASPD_N_POOLS_TO_DEAD = 320


class V3BatchTopK(nn.Module):
    def __init__(
        self,
        n_features: int,
        top_k: int,
        *,
        pool_anchors: int | None = None,
        device: torch.device | str | None = None,
        sync_statistics: bool = True,
        materialize_n_selected: bool = True,
        validate_nonnegative: bool = True,
    ):
        super().__init__()
        self.spec = SparsitySpec(
            n_features=n_features,
            selection_score="S1",
            diffing="D0",
            top_k=top_k,
            pool_tokens=pool_anchors,
        )
        self.partition: Partition | None = None
        self.use_dual_topk = False
        self.register_buffer("partition_thresholds", None, persistent=False)
        self.sync_statistics = sync_statistics
        self.materialize_n_selected = materialize_n_selected
        self.validate_nonnegative = validate_nonnegative
        self.register_buffer(
            "feature_fire_counts", torch.zeros(n_features, dtype=torch.long, device=device)
        )
        self.register_buffer(
            "accepted_anchor_count", torch.zeros((), dtype=torch.long, device=device)
        )
        self.register_buffer(
            "threshold", torch.zeros((), dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "n_pools_not_active",
            torch.zeros(n_features, dtype=torch.float32, device=device),
        )

    @property
    def dead_features(self) -> Tensor:
        return self.n_pools_not_active >= ORIGINAL_ASPD_N_POOLS_TO_DEAD

    @torch.no_grad()
    def _observe(self, code: SparseCode, valid_anchors: Tensor) -> None:
        values = code.values[valid_anchors]
        pool_anchors = self.spec.pool_tokens or max(1, values.shape[0])
        for start in range(0, values.shape[0], pool_anchors):
            pool = values[start : start + pool_anchors]
            positive = pool > 0
            local_minimum = pool.float().masked_fill(~positive, float("inf")).min()
            if (
                self.sync_statistics
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                torch.distributed.all_reduce(
                    local_minimum, op=torch.distributed.ReduceOp.MIN
                )
            candidate = (
                self.threshold * (1.0 - ORIGINAL_ASPD_THRESHOLD_LR)
                + ORIGINAL_ASPD_THRESHOLD_LR * local_minimum
            )
            self.threshold.copy_(
                torch.where(torch.isfinite(local_minimum), candidate, self.threshold)
            )
            fired = positive.any(dim=0).to(self.n_pools_not_active.dtype)
            if (
                self.sync_statistics
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                torch.distributed.all_reduce(fired, op=torch.distributed.ReduceOp.MAX)
            fired_mask = fired > 0
            self.n_pools_not_active.add_((~fired_mask).to(self.n_pools_not_active.dtype))
            self.n_pools_not_active[fired_mask] = 0

    def install_partition(self, partition: Partition, *, dual: bool) -> None:
        if self.partition is not None or partition.is_delta.numel() != self.spec.n_features:
            raise ValueError("Cannot replace the frozen Delta-ASPD gate partition")
        self.partition = partition
        self.use_dual_topk = dual
        self.partition_thresholds = self.threshold.detach().repeat(2)

    @torch.no_grad()
    def _observe_partition_thresholds(self, code: SparseCode, valid_anchors: Tensor) -> None:
        if self.partition is None or self.partition_thresholds is None:
            return
        values = code.values[valid_anchors]
        pool_anchors = self.spec.pool_tokens or max(1, values.shape[0])
        groups = (self.partition.shared, self.partition.delta)
        for start in range(0, values.shape[0], pool_anchors):
            pool = values[start:start + pool_anchors].float()
            minima = torch.stack([
                (group := pool.index_select(-1, indices)).masked_fill(
                    group <= 0, float("inf"),
                ).min()
                for indices in groups
            ])
            if self.sync_statistics and torch.distributed.is_initialized():
                torch.distributed.all_reduce(minima, op=torch.distributed.ReduceOp.MIN)
            threshold = self.partition_thresholds
            candidate = threshold.lerp(minima, ORIGINAL_ASPD_THRESHOLD_LR)
            threshold.copy_(torch.where(minima.isfinite(), candidate, threshold))

    def forward(
        self, scores: Tensor, valid_anchors: Tensor, *, update_statistics: bool = True
    ) -> SparseCode:
        if self.validate_nonnegative and torch.any(scores < 0):
            raise ValueError("v3 BatchTopK requires non-negative feature scores")
        if self.use_dual_topk:
            from aspd.multimodel.v3.delta_aspd import dual_topk

            assert self.partition is not None
            code = dual_topk(
                scores, valid_anchors, self.spec, self.partition,
                materialize_n_selected=self.materialize_n_selected,
            )
        else:
            code = batch_topk(
                scores,
                valid_anchors,
                self.spec,
                materialize_n_selected=self.materialize_n_selected,
            )
        if update_statistics:
            with torch.no_grad():
                self.feature_fire_counts.add_(code.gate[valid_anchors].sum(dim=0))
                self.accepted_anchor_count.add_(valid_anchors.sum())
                self._observe(code, valid_anchors)
                self._observe_partition_thresholds(code, valid_anchors)
        return code

    def utilization(self) -> dict[str, Tensor | int]:
        return {
            "accepted_anchor_count": int(self.accepted_anchor_count.item()),
            "feature_fire_counts": self.feature_fire_counts.detach().clone(),
            "used_feature_count": int((self.feature_fire_counts > 0).sum().item()),
            "never_fired_feature_count": int(
                (self.feature_fire_counts == 0).sum().item()
            ),
            "dead_feature_count": int(self.dead_features.sum().item()),
            # "Dead" is the historical AuxK threshold (320 consecutive pools).  Keep a
            # separately named field so reports do not confuse lifetime non-use with
            # recent inactivity.
            "recently_dead_feature_count": int(self.dead_features.sum().item()),
            "threshold": self.threshold.detach().clone(),
        }
