"""Paired stratified estimates on exact digits and propagated destinations."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

NAMES = ("exact", "digits", "overflow", "propagation", "units_propagation")


def counts(prediction, truth, propagation, units):
    good = prediction == truth
    return np.stack(
        (
            good.all(axis=1),
            good.sum(axis=1),
            good[:, 0],
            (good & propagation).sum(axis=1),
            (good & units).sum(axis=1),
        ),
        axis=1,
    ).astype(np.int16)


def denom(propagation, units):
    n = len(propagation)
    return np.stack(
        (np.ones(n), np.full(n, 6), np.ones(n), propagation.sum(1), units.sum(1)), axis=1
    )


def rate(sums, total):
    return {k: (float(s / t) if t else None) for k, s, t in zip(NAMES, sums, total, strict=True)}


def native_report(predictions, truth, prop, units):
    result = counts(predictions, truth, prop, units)
    n = len(result)
    return dict(
        n=n,
        errors=n - int(result[:, 0].sum()),
        metrics=rate(result.sum(0), denom(prop, units).sum(0)),
        per_digit=(predictions == truth).sum(0).tolist(),
        propagation_digits=int(prop.sum()),
        units_propagation_digits=int(units.sum()),
    )


def interval(x):
    usable = x[np.isfinite(x)]
    return np.quantile(usable, (0.025, 0.975)).tolist() if len(usable) >= 0.95 * len(x) else None


def paired(edited, native, comparison, truth, prop, units, strata, *, draws=2000):
    """Resample paired input rows within their fixed enrichment strata."""
    y, b, other = (counts(p, truth, prop, units) for p in (edited, native, comparison))
    d = denom(prop, units)
    generator = np.random.default_rng(270991)
    samples = np.zeros((draws, 4, len(NAMES)))
    joined = np.concatenate((y, b, other, d), axis=1).astype(np.int16)
    for key in np.unique(strata):
        rows = joined[strata == key]
        unique, frequencies = np.unique(rows, axis=0, return_counts=True)
        weights = generator.multinomial(len(rows), frequencies / len(rows), size=draws)
        samples += (weights @ unique).reshape(samples.shape)
    den = samples[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        bootstrap = (samples[:, 0] - samples[:, 2]) / den
        rel = (samples[:, 0, 0] - samples[:, 1, 0]) / (den[:, 0] - samples[:, 1, 0])
    base_errors = int(len(b) - b[:, 0].sum())
    corrected = int(((y[:, 0] == 1) & (b[:, 0] == 0)).sum())
    corrupted = int(((y[:, 0] == 0) & (b[:, 0] == 1)).sum())
    wins = int(((y[:, 0] == 1) & (other[:, 0] == 0)).sum())
    losses = int(((y[:, 0] == 0) & (other[:, 0] == 1)).sum())
    return dict(
        n=len(b),
        native_errors=base_errors,
        corrected=corrected,
        corrupted=corrupted,
        net=corrected - corrupted,
        edited=rate(y.sum(0), d.sum(0)),
        native=rate(b.sum(0), d.sum(0)),
        comparison=rate(other.sum(0), d.sum(0)),
        difference=rate((y - other).sum(0), d.sum(0)),
        ci95={k: interval(bootstrap[:, i]) for i, k in enumerate(NAMES)},
        relative_error_reduction=(corrected - corrupted) / base_errors if base_errors else None,
        relative_error_reduction_ci95=interval(rel),
        comparison_wins=wins,
        comparison_losses=losses,
        exact_superiority_p=binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue
        if wins + losses
        else 1.0,
    )


def holm(entries):
    previous = 0.0
    for i, row in enumerate(sorted(entries, key=lambda r: r["exact_superiority_p"])):
        previous = max(previous, min(1.0, (len(entries) - i) * row["exact_superiority_p"]))
        row["holm_p"] = previous
