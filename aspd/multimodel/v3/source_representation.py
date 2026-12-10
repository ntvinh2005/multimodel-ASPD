"""Descriptive covariance statistics and paired document resampling."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

PC_COUNTS = (1, 8, 32, 64, 128)
QUANTILES = (0.01, 0.1, 0.5, 0.9, 0.99)


def quantiles(vector: Tensor) -> list[float]:
    return torch.quantile(
        vector.float(), vector.new_tensor(QUANTILES, dtype=torch.float32)
    ).tolist()


def centered(matrix: Tensor) -> Tensor:
    return matrix - matrix.mean(dim=0)


def spectral_summary(eigenvalues: Tensor, available: int) -> dict:
    spectrum = eigenvalues.flip(-1)[..., :available].double().clamp_min(0)
    mass = spectrum.sum(dim=-1)
    if bool((mass <= 0).any()):
        raise ValueError("centered covariance must contain nonzero variation")
    fractions = spectrum / mass[..., None]
    entropy = -torch.special.xlogy(fractions, fractions).sum(dim=-1)
    return {
        "effective_rank": entropy.exp().tolist(),
        "normalized_effective_rank": (entropy.exp() / available).tolist(),
        "stable_rank": (mass / spectrum[..., 0]).tolist(),
        "top_variance": {str(k): fractions[..., :k].sum(dim=-1).tolist() for k in PC_COUNTS},
    }


def diversity(matrix: Tensor, documents: Tensor, *, reference=False) -> dict:
    """Exact eigenspectrum in the smaller feature/anchor space."""
    x = matrix.to(dtype=torch.float64 if reference else torch.float32)
    n, width = x.shape
    available = min(n - 1, width)
    z = centered(x)
    covariance = (z.mT @ z if width < n else z @ z.mT) / (n - 1)
    spectrum = torch.linalg.eigvalsh(covariance)
    answer = spectral_summary(spectrum, available)
    norms = torch.linalg.vector_norm(x, dim=1)
    normalized = x / norms.clamp_min(1e-12)[:, None]
    counts = torch.bincount(documents)
    group_vectors = x.new_zeros((counts.numel(), width)).index_add_(0, documents, normalized)
    pair_count = n * n - int(counts.square().sum())
    cross = normalized.sum(0).double().square().sum() - group_vectors.double().square().sum()
    coordinate_variance = z.square().mean(0)
    top = coordinate_variance.topk(min(width, 8))
    answer.update(
        row_count=n,
        width=width,
        available_dimension=available,
        norm_quantiles=quantiles(norms),
        cross_document_cosine=float(cross / pair_count) if pair_count else None,
        common_mean_energy=float(x.mean(0).square().sum() / norms.square().mean()),
        max_coordinate_variance_share=float(top.values[0] / coordinate_variance.sum()),
        outlier_coordinates=[
            {
                "index": i,
                "variance": float(v),
                "mean": float(x[:, i].mean()),
                "max_absolute_activation": float(x[:, i].abs().max()),
            }
            for i, v in zip(top.indices.tolist(), top.values.tolist(), strict=True)
        ],
        singular_values=(spectrum.flip(0)[:available].clamp_min(0) * (n - 1)).sqrt().tolist(),
    )
    return answer


def aligned_cka(left: Tensor, right: Tensor) -> Tensor:
    x, y = centered(left), centered(right)
    numerator = (x.mT @ y).square().sum(dtype=torch.float64)
    denominator = torch.linalg.matrix_norm(x.mT @ x) * torch.linalg.matrix_norm(y.mT @ y)
    return numerator / denominator


def block_cka(
    left: Tensor,
    right: Tensor,
    left_width: int,
    right_width: int,
    left_covariance: Tensor,
    right_covariance: Tensor,
) -> dict:
    """Calculate all layer-pair entries from one block cross-product."""
    cross = left_covariance if left is right else left.mT @ right
    nx, ny = left.shape[1] // left_width, right.shape[1] // right_width

    def norms(covariance, width, count):
        return torch.stack(
            [
                torch.linalg.matrix_norm(
                    covariance[i * width : (i + 1) * width, i * width : (i + 1) * width]
                )
                for i in range(count)
            ]
        )

    # A dimensioned view preserves layer order without an additional full copy.
    blocks = cross.reshape(nx, left_width, ny, right_width)
    powers = torch.stack(
        [
            torch.stack([blocks[i, :, j, :].square().sum(dtype=torch.float64) for j in range(ny)])
            for i in range(nx)
        ]
    )
    per_layer = powers / (
        norms(left_covariance, left_width, nx)[:, None]
        * norms(right_covariance, right_width, ny)[None, :]
    )
    concat = powers.sum() / (
        torch.linalg.matrix_norm(left_covariance) * torch.linalg.matrix_norm(right_covariance)
    )
    return {"layers": per_layer.tolist(), "concatenated": float(concat)}


def document_design(
    document_ids: Sequence[str], pool_ids: Sequence[int], *, rows_per_document=4, draws=64, seed=312
) -> tuple[Tensor, Tensor, Tensor]:
    """Matched rows, document bootstrap indices and pool-stratified document nulls."""
    rng = torch.Generator().manual_seed(seed)
    groups = {}
    for index, (doc, pool) in enumerate(zip(document_ids, pool_ids, strict=True)):
        selected_pool, rows = groups.setdefault(doc, (pool, []))
        if selected_pool != pool:
            raise ValueError("one document cannot span scientific pools")
        rows.append(index)
    order = {}
    for pool, _ in groups.values():
        order.setdefault(pool, [])
    for pool, rows in groups.values():
        if len(rows) >= rows_per_document:
            order[pool].append(rows)
    # The same within-document quantiles can travel together in the null.
    # Cap per-pool document counts to bound the exact bootstrap eigenspectra.
    blocks, strata = [], []
    for documents in order.values():
        if len(documents) < 2:
            continue
        selected = torch.randperm(len(documents), generator=rng)[:16].tolist()
        strata.append(torch.arange(len(blocks), len(blocks) + len(selected)))
        for index in selected:
            rows = documents[index]
            blocks.append(
                [rows[i] for i in torch.linspace(0, len(rows) - 1, rows_per_document).long()]
            )
    if len(blocks) < 2:
        raise ValueError("document-blocked analysis needs at least two documents in a pool")
    rows = torch.tensor(blocks)
    bootstrap, shuffled = [], []
    for _ in range(draws):
        bootstrap.append(
            torch.cat([s[torch.randint(len(s), (len(s),), generator=rng)] for s in strata])
        )
        shuffled.append(
            torch.cat([s.roll(int(torch.randint(1, len(s), (), generator=rng))) for s in strata])
        )
    slots = torch.arange(rows.numel()).reshape_as(rows)
    return (
        rows.flatten(),
        slots[torch.stack(bootstrap)].flatten(1),
        slots[torch.stack(shuffled)].flatten(1),
    )


def centered_gram(matrix: Tensor) -> Tensor:
    x = centered(matrix.float())
    return (x @ x.mT).double()


def resample_gram(gram: Tensor, indices: Tensor) -> Tensor:
    resampled = gram[indices[:, :, None], indices[:, None, :]]
    resampled = resampled - resampled.mean(dim=-1, keepdim=True)
    return resampled - resampled.mean(dim=-2, keepdim=True)


def spectral_draws(gram: Tensor, draws: Tensor, width: int) -> dict:
    eigen = torch.cat(
        [torch.linalg.eigvalsh(resample_gram(gram, chunk).float()) for chunk in draws.split(8)]
    )
    return spectral_summary(eigen, min(eigen.shape[-1] - 1, width))


def gram_cka(left: Tensor, right: Tensor) -> Tensor:
    return (left * right).sum(dim=(-1, -2)) / (
        torch.linalg.matrix_norm(left) * torch.linalg.matrix_norm(right)
    )


def interval(samples) -> list[float]:
    x = torch.as_tensor(samples, dtype=torch.float64)
    return torch.quantile(x, x.new_tensor([0.025, 0.975])).tolist()
