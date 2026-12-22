import math

import torch

from aspd.multimodel.cli.audit_gemma4_uab_checkpoint import (
    SUFFICIENT_STATS,
    delta_metrics,
    document_bootstrap,
    factor_statistics,
)


def test_rank_one_norms_cosine_and_rescaling_match_explicit_operators():
    rng = torch.Generator().manual_seed(105)
    ru, tu = torch.randn(2, 16, 3, generator=rng, dtype=torch.float64)
    rv, tv = torch.randn(2, 16, 5, generator=rng, dtype=torch.float64)
    ru[0].zero_()
    tu[1] = -ru[1]
    tv[1] = rv[1]
    rows = factor_statistics(ru, rv, tu, tv)
    reference, target = ru[:, :, None] * rv[:, None, :], tu[:, :, None] * tv[:, None, :]
    norms_r, norms_t = reference.flatten(1).norm(dim=1), target.flatten(1).norm(dim=1)
    torch.testing.assert_close(rows[:, 0], norms_r)
    torch.testing.assert_close(rows[:, 1], norms_t)
    torch.testing.assert_close(rows[:, 2], (target - reference).flatten(1).norm(dim=1))
    cosine = (target * reference).flatten(1).sum(dim=1) / (norms_r * norms_t)
    torch.testing.assert_close(rows[:, 3], cosine, equal_nan=True)
    torch.testing.assert_close(rows, factor_statistics(ru * -2, rv / -2, tu / 4, tv * 4), equal_nan=True)


def test_delta_ratio_uses_sums_and_zero_prediction_has_no_cosine():
    records = [dict(zip(SUFFICIENT_STATS, values, strict=True)) for values in (
        (4, 4, 0, 0), (1, 1, 0, 0),
    )]
    result = delta_metrics(records)
    assert result["relative_squared_error"] == 1.0
    assert result["cosine"] is None
    assert delta_metrics([])["relative_squared_error"] is None


def test_uncertainty_resamples_whole_documents_and_keeps_partial_pool_records_together():
    a, b, c = [dict(zip(SUFFICIENT_STATS, values, strict=True)) for values in (
        (1, 2, 1, 1), (3, 18, 3, 3), (8, 4, 4, 0),
    )]
    result = document_bootstrap({"doc-b": [c], "doc-a": [a, b]}, [[0, 0], [1, 1], [0, 1]] * 20)
    assert result["documents"] == 2
    assert result["resolved_draws"] == 60
    assert result["relative_squared_error_95"] == [0.2, 2]
    assert result["cosine_95"] == [0, 4 / math.sqrt(80)]
