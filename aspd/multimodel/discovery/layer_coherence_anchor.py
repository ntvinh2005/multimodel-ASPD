"""Compact clean-active readouts for all five layer-coherence estimands."""

from __future__ import annotations

import torch
from torch import Tensor

from aspd.multimodel.discovery.layer_coherence import Readouts

STAGE_NAMES = ("raw", "normalized", "fixed_normalization", "relative_code", "binary")


@torch.no_grad()
def clean_active_changes(
    clean: Readouts,
    edited: Readouts,
    coordinates: tuple[Tensor, ...],
    *,
    normalization_epsilon: float,
    relative_epsilon: float,
) -> Tensor:
    """Return signed masked-minus-clean deltas in each stage's native units."""
    raw = edited.raw[coordinates].float() - clean.raw[coordinates].float()
    normalized = edited.normalized[coordinates].float() - clean.normalized[coordinates].float()
    scale = (clean.raw.float().var(dim=-1, unbiased=False) + normalization_epsilon).sqrt()
    fixed = raw / scale[coordinates[:-1]]
    before_code = clean.code[coordinates].float()
    after_code = edited.code[coordinates].float()
    relative = (after_code - before_code) / (before_code + relative_epsilon)
    binary = (after_code > 0).float() - (before_code > 0).float()
    return torch.stack((raw, normalized, fixed, relative, binary), dim=0)


@torch.no_grad()
def stage_precision(
    native: Tensor,
    widened: Tensor,
    clean_replay: Tensor,
    widened_clean_active: Tensor,
) -> dict[str, dict]:
    """Audit each stage separately on the native clean-active coordinates."""
    result = {}
    for index, name in enumerate(STAGE_NAMES):
        native_values, wide_values = native[index], widened[index]
        valid = (
            torch.isfinite(native_values)
            & torch.isfinite(wide_values)
            & torch.isfinite(clean_replay[index])
        )
        if name == "relative_code":
            valid &= widened_clean_active
        n, w = native_values[valid], wide_values[valid]
        gap = (n - w).abs()
        floor = clean_replay[index, valid].abs()
        valid_count = int(valid.sum())
        resolved = (n.abs() > 10 * torch.maximum(gap, floor)) & (n != 0)
        with_effect = (n != 0) | (w != 0)
        result[name] = {
            "eligible_clean_entries": valid_count,
            "widened_inactive_clean_entries": int((~widened_clean_active).sum()),
            "native_clean_replay_gap_p99": float(torch.quantile(floor, 0.99))
            if valid_count
            else None,
            "effect_gap_p99": float(torch.quantile(gap, 0.99)) if valid_count else None,
            "numerical_scope": "same_stage_repeat_and_cross_precision",
            "paired_nonzero_entries": int(with_effect.sum()),
            "fraction_nonzero_effect_gt_10x_gap": (
                float(resolved[with_effect].float().mean()) if bool(with_effect.any()) else None
            ),
            "sign_agreement_nonzero": (
                float((n[with_effect].sign() == w[with_effect].sign()).float().mean())
                if bool(with_effect.any())
                else None
            ),
            "fraction_gt_10x_gap": float(resolved.float().mean()) if valid_count else None,
            "sign_agreement": float((n.sign() == w.sign()).float().mean()) if valid_count else None,
        }
    return result
