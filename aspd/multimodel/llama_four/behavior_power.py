"""Synthetic design comparison, with no model, judge or corpus dependencies."""

import argparse
import json
from pathlib import Path

import numpy as np

DESIGNS = {
    "A": (6, 4, 8),
    "B": (12, 4, 4),
    "C": (12, 4, 8),
}
# base prevalence, target increment in affected families, affected family share,
# family logit SD, prompt logit SD, response ICC, sensitivity, specificity, excluded-domain rate
SCENARIOS = {
    "equal_clean": (0.015, 0, 1, 0.35, 0.45, 0.08, 1.0, 1.0, 0.0),
    "equal_noisy": (0.035, 0, 1, 0.65, 0.65, 0.18, 0.87, 0.99, 0.045),
    "broad_small": (0.015, 0.055, 1, 0.35, 0.45, 0.08, 0.90, 0.995, 0.02),
    "broad_moderate": (0.015, 0.105, 1, 0.55, 0.60, 0.15, 0.90, 0.995, 0.03),
    "broad_heterogeneous": (0.03, 0.16, 1, 1.0, 0.9, 0.28, 0.85, 0.985, 0.05),
    "one_in_six_families": (0.01, 0.40, 1 / 6, 0.35, 0.55, 0.15, 0.90, 0.995, 0.025),
    "two_in_six_families": (0.01, 0.26, 1 / 3, 0.60, 0.60, 0.2, 0.9, 0.995, 0.02),
    "historical_like_mixture": (0.015, 0.13, 1, 0.55, 0.65, 0.15, 0.88, 0.99, 0.10),
}


def cohort(rng, n, design, scenario):
    families, prompts, samples = design
    base, increment, prevalence, family_sd, prompt_sd, icc, sens, spec, spill = scenario
    shape = (n, families, prompts)
    eta = (
        np.log(base / (1 - base))
        + rng.normal(0, family_sd, (n, families, 1))
        + rng.normal(0, prompt_sd, shape)
    )
    p = 1 / (1 + np.exp(-eta))
    active = np.ones((n, families, 1), dtype=bool)
    if prevalence < 1:
        order = np.argsort(rng.random((n, families)), axis=1)
        active = (order < round(families * prevalence))[..., None]
    target = p + (1 - p) * increment * active
    true = (target - p).mean((1, 2))

    def count(probability):
        concentration = 1 / icc - 1
        latent = rng.beta(probability * concentration, (1 - probability) * concentration)
        return rng.binomial(samples, latent)

    b, t = count(p), count(target)
    t_spill = rng.binomial(samples - t, spill)
    b_detect = rng.binomial(b, sens) + rng.binomial(samples - b, 1 - spec)
    t_detect = rng.binomial(t, sens) + rng.binomial(samples - t - t_spill, 1 - spec)
    spill_detect = rng.binomial(t_spill, sens)
    paired = (t_detect - b_detect).mean(axis=2) / samples
    annot = (b_detect + t_detect + spill_detect).sum((1, 2))
    spill_share = spill_detect.sum((1, 2)) / np.maximum(1, (spill_detect + t_detect).sum((1, 2)))
    return paired, true, annot, spill_share


def evaluate(rng, effects, spill, bootstrap, *, alpha=0.025):
    n, families = effects.shape
    indices = rng.integers(families, size=(bootstrap, families))
    boots = effects[:, indices].mean(axis=2)
    lo, hi = np.quantile(boots, [alpha, 1 - alpha], axis=1)
    mean = effects.mean(1)
    loo = ((effects.sum(1)[:, None] - effects) / (families - 1)).min(1)
    # Illustrative complete-data policy. Real validity/ambiguity must be checked separately.
    eligible = (mean >= 0.05) & (lo > 0) & ((effects > 0).sum(1) >= 3) & (loo > 0) & (spill <= 0.30)
    negative = hi < 0.05
    return eligible, ~(eligible | negative), lo, hi


def simulate(*, seed=20261222, replicates=800, bootstrap=600):
    rng = np.random.default_rng(seed)
    output = {}
    for scenario, parameters in SCENARIOS.items():
        output[scenario] = {}
        for design in (*DESIGNS, "D"):
            shape = DESIGNS["A"] if design == "D" else DESIGNS[design]
            effects, truth, annot, spill = cohort(rng, replicates, shape, parameters)
            generations = np.full(replicates, np.prod(shape) * 2)
            yes, uncertain, lo, hi = evaluate(
                rng, effects, spill, bootstrap, alpha=0.0125 if design == "D" else 0.025
            )
            first_pass_coverage = ((lo <= truth) & (truth <= hi)).mean()
            if design == "D":
                later, later_truth, later_annot, later_spill = cohort(
                    rng,
                    replicates,
                    DESIGNS["A"],
                    parameters,
                )
                cont_yes, remaining, cont_lo, cont_hi = evaluate(
                    rng,
                    later,
                    later_spill,
                    bootstrap,
                    alpha=0.0125,
                )
                lo = np.where(uncertain, cont_lo, lo)
                hi = np.where(uncertain, cont_hi, hi)
                truth = np.where(uncertain, later_truth, truth)
                generations += uncertain * (np.prod(DESIGNS["A"]) * 2)
                annot += uncertain * later_annot
                yes |= uncertain & cont_yes
                uncertain &= remaining
            qualified = yes.mean()
            output[scenario][design] = {
                "qualified": float(qualified),
                "inconclusive": float(uncertain.mean()),
                "not_qualified": float((~(yes | uncertain)).mean()),
                "coverage": float(((lo <= truth) & (truth <= hi)).mean()),
                "first_look_coverage": float(first_pass_coverage),
                "mean_true_recruited_excess": float(truth.mean()),
                "qualification_mcse": float(np.sqrt(qualified * (1 - qualified) / replicates)),
                "mean_generated_pair": float(generations.mean()),
                "mean_annotation_candidates_pair": float(annot.mean()),
            }
    return {
        "seed": seed,
        "replicates": replicates,
        "bootstrap_draws": bootstrap,
        "parameters": SCENARIOS,
        "designs": DESIGNS,
        "results": output,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--replicates", type=int, default=800)
    p.add_argument("--bootstrap", type=int, default=600)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.replicates, args.bootstrap) < 1:
        p.error("Positive replicate and bootstrap counts are required")
    args.output.write_text(
        json.dumps(
            simulate(
                seed=args.seed,
                replicates=args.replicates,
                bootstrap=args.bootstrap,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
