"""Read-only layer-input interventions on the frozen Multimodel ASPD encoder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

BANKS = ("pre", "mid")
MODELS = ("gemma", "smol", "granite")
STAGES = ("projection", "normalized", "relu", "code")


@dataclass(frozen=True)
class Readouts:
    raw: Tensor
    normalized: Tensor
    scores: Tensor
    code: Tensor

    def stages(self):
        return self.raw, self.normalized, self.scores, self.code

    @property
    def support(self):
        return self.code > 0


def replace_layer(
    inputs: tuple[Tensor, ...],
    offset: int,
    *,
    mean: Tensor | None = None,
    anchor: int | None = None,
) -> tuple[Tensor, ...]:
    """Return layer inputs for a single local-encoder call, preserving clean targets."""
    if len(inputs) != 8 or not 0 <= offset < 8:
        raise ValueError("expected one selected offset in an eight-layer local input")
    original = inputs[offset]
    if mean is not None and mean.shape != original.shape[-1:]:
        raise ValueError("calibration vector width does not match the masked layer")
    replacement = (
        torch.zeros_like(original) if mean is None else mean.to(original).expand_as(original)
    )
    if anchor is not None:
        if original.shape[0] != 1 or not 0 <= anchor < original.shape[1]:
            raise ValueError("out-of-range diagnostic anchor")
        localized = original.clone()
        localized[0, anchor] = replacement[0, anchor]
        replacement = localized
    return (*inputs[:offset], replacement, *inputs[offset + 1 :])


@torch.no_grad()
def readout(
    owner,
    site: str,
    tokens,
    valid: Tensor,
    *,
    clean: Readouts | None = None,
    anchor: int | None = None,
) -> Readouts:
    encoder = owner.shared_encoders[site]
    scores, normalized = encoder.forward_with_logits(tokens, valid)
    raw = encoder.readout.latest_projection_logits
    if clean is not None:
        if anchor is None or scores.shape != clean.scores.shape:
            raise ValueError("isolated anchor replay requires identical encoder geometry")
        # Reinsert the changed anchor, then run the original full-pool BatchTopK.
        merged = []
        for original, changed in zip(clean.stages()[:3], (raw, normalized, scores), strict=True):
            stage = original.clone()
            stage[:, anchor : anchor + 1] = changed[:, anchor : anchor + 1]
            merged.append(stage)
        raw, normalized, scores = merged
    code = owner.gates[site](scores, valid, update_statistics=False).values
    return Readouts(raw, normalized, scores, code)


@torch.no_grad()
def score_summary(
    clean: Readouts,
    edited: Readouts,
    docs: Tensor,
    epsilon: float,
    normalization_epsilon: float = 1e-5,
):
    """Per-stage sufficient statistics and clean-active document sums."""
    active = clean.support[0]
    first, second = active, edited.support[0]
    intersection = first & second
    union = first | second
    threshold = clean.code[clean.support].min()
    # Threshold ties are reported separately. Natural top-k resolves ties itself.
    above = edited.scores[0] > threshold
    equal = edited.scores[0] == threshold
    stages = []
    normalized_document_sums = None
    for stage, (a, b) in enumerate(zip(clean.stages(), edited.stages(), strict=True)):
        delta = b[0].float() - a[0].float()
        abs_delta = delta.abs()
        on_support = abs_delta * active
        stages.append(
            torch.stack(
                (
                    abs_delta.sum(dim=0),
                    delta.sum(dim=0),
                    on_support.sum(dim=0),
                    (delta * active).sum(dim=0),
                )
            )
        )
        if stage == 1:
            normalized_document_sums = docs @ on_support

    delta_relative = (
        (edited.code.float() - clean.code.float()).abs() / (clean.code.float().abs() + epsilon)
    )[0]
    a, b = clean.code[0].float(), edited.code[0].float()
    vals = torch.stack((a.sum(), b.sum(), a.square().sum(), b.square().sum(), (a * b).sum()))
    vals = vals.cpu().numpy().astype(np.float64)
    num = a.numel()
    x, y, xx, yy, xy = vals
    denom = np.sqrt(max(0, xx - x * x / num) * max(0, yy - y * y / num))
    jaccard = intersection.sum(dim=-1).float() / union.sum(dim=-1).clamp_min(1)
    context_size = first.shape[0]
    summary = {
        "jaccard": float(jaccard.mean()),
        "code_correlation": float((xy - x * y / num) / denom) if denom else None,
        "pool_threshold_clean": float(threshold),
        "pool_threshold_masked": float(edited.code[edited.support].min()),
        "active_clean": int(first.sum()),
        "active_masked": int(second.sum()),
        "retained": int(intersection.sum()),
        "activated": int((second & ~first).sum()),
        "deactivated": int((first & ~second).sum()),
        "retained_strictly_above_clean_threshold": int((first & above).sum()),
        "clean_active_tied_at_clean_threshold": int((first & equal).sum()),
        "observed_active_features_in_pool": int(second.any(dim=0).sum()),
        "anchors": context_size,
    }
    arrays = {
        "stages": torch.stack(stages).cpu().numpy(),
        "normalized_document_sums": normalized_document_sums.cpu().numpy(),
        "relative": delta_relative.sum(dim=0).cpu().numpy(),
        "relative_active": (delta_relative * active).sum(dim=0).cpu().numpy(),
        "fires": second.sum(dim=0).cpu().numpy(),
        "new_fires": (second & ~first).sum(dim=0).cpu().numpy(),
        "lost_fires": (first & ~second).sum(dim=0).cpu().numpy(),
    }
    clean_std = (clean.raw[0].float().var(dim=-1, unbiased=False) + normalization_epsilon).sqrt()
    fixed_scale = (edited.raw[0].float() - clean.raw[0].float()) / clean_std[:, None]
    rebasing = edited.normalized[0].float() - clean.normalized[0].float() - fixed_scale
    arrays["normalization_split"] = (
        torch.stack(
            [
                delta.sum(dim=0)
                for delta in (
                    fixed_scale.abs(),
                    fixed_scale,
                    rebasing.abs(),
                    rebasing,
                    fixed_scale.abs() * active,
                    fixed_scale * active,
                    rebasing.abs() * active,
                    rebasing * active,
                )
            ]
        )
        .cpu()
        .numpy()
    )
    return summary, arrays


def coherence(sensitivity: np.ndarray, floor: np.ndarray | float):
    maximum = np.max(sensitivity, axis=-2)
    return np.divide(
        sensitivity.sum(axis=-2),
        maximum,
        out=np.full_like(maximum, np.nan, dtype=np.float64),
        where=np.isfinite(maximum) & (maximum > floor),
    )


def sensitivity_from_sums(values: np.ndarray, count: np.ndarray):
    return np.divide(
        values, count, out=np.full_like(values, np.nan, dtype=np.float64), where=count > 0
    )


def distribution(values):
    values = values[np.isfinite(values)]
    if not len(values):
        return {"resolved": 0, "mean": None, "median": None, "quantiles": None, "le2": None}
    return {
        "resolved": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "quantiles": np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
        "le2": float((values <= 2).mean()),
    }


def document_bootstrap(sums, counts, floor, *, repeats, seed):
    """Resample document clusters, retaining every pool contribution from each document."""
    rng = np.random.default_rng(seed)
    count, layers, features = sums.shape
    indices = rng.multinomial(count, np.full(count, 1 / count), size=repeats).astype(np.float32)
    # Batch resamples so only a handful of cohort-wide gate matrices are live.
    result = []
    for start in range(0, repeats, 8):
        weights = indices[start : start + 8]
        draws = (weights @ sums.reshape(count, layers * features)).reshape(-1, layers, features)
        active = weights @ counts
        sens = sensitivity_from_sums(draws, active[:, None, :])
        global_c = coherence(sens, floor)
        within = [coherence(sens[:, i : i + 8], floor) for i in range(0, layers, 8)]
        for row in zip(global_c, *within, strict=True):
            result.append(
                [
                    [s[k] for k in ("mean", "median", "le2")]
                    for s in (distribution(vec) for vec in row)
                ]
            )
    finite = np.asarray(result, dtype=np.float64)
    return np.nanquantile(finite, [0.025, 0.975], axis=0).transpose(1, 2, 0).tolist()
