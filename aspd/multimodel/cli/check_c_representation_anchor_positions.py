"""Compare endpoint and interior document subsamples in the same frozen caches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from aspd.multimodel.cli.experiment_c_source_representations import (
    DOMAINS,
    ORDER,
    SITES,
    read,
    write,
)
from aspd.multimodel.cli.report_experiment_c_source_representations import PAIRS, layer_targets
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.source_representation import (
    centered_gram,
    document_design,
    gram_cka,
    interval,
    resample_gram,
    spectral_draws,
)


def compare(cache):
    results = {}
    first_position_energy = {}
    receipts = [read(cache / f"pool-{i:02d}.json") for i in range(16)]
    tensors = [
        torch.load(cache / f"pool-{i:02d}.pt", weights_only=True, mmap=True)["native"]
        for i in range(16)
    ]
    for domain in DOMAINS:
        pools = [i for i, receipt in enumerate(receipts) if receipt["domain"] == domain]
        locations = [(i, j) for i in pools for j in range(len(receipts[i]["rows"]))]
        labels = [receipts[i]["rows"][j]["document_id"] for i, j in locations]
        by_doc = defaultdict(list)
        for index, label in enumerate(labels):
            by_doc[label].append(index)
        positions = torch.tensor(
            [
                receipts[pool]["rows"][row]["native_token_positions"]["smol"]
                for pool, row in locations
            ]
        )
        first_position_energy[domain] = {}
        for site in SITES:
            energy = torch.cat(
                [
                    tensors[pool]["smol"][site][:, 3].float().square().sum(dim=-1).double()
                    for pool in pools
                ]
            )
            first_position_energy[domain][site] = {
                "native_layer": 11,
                "anchors": len(positions),
                "native_position_zero_anchors": int((positions == 0).sum()),
                "native_position_zero_share_of_total_squared_norm": float(
                    energy[positions == 0].sum() / energy.sum()
                ),
                "largest_to_median_norm_ratio": float((energy.max() / energy.median()).sqrt()),
            }
        endpoints, bootstrap, shuffled = document_design(
            labels,
            [i for i, _ in locations],
            rows_per_document=2,
            draws=64,
        )
        interior = []
        for chunk in endpoints.tolist()[::2]:
            rows = by_doc[labels[chunk]]
            interior.extend(rows[round(q * (len(rows) - 1))] for q in (0.25, 0.75))
        domains = {}
        for name, sampled in (("endpoints", endpoints.tolist()), ("interior_quartiles", interior)):
            sample_positions = [locations[i] for i in sampled]
            domains[name] = {"anchors": len(sampled), "documents": len(sampled) // 2, "sites": {}}
            for site in SITES:
                matrices = {
                    model: torch.stack(
                        [tensors[p][model][site][i].float() for p, i in sample_positions]
                    )
                    for model in ORDER
                }
                site_rows = {}
                for space in ("raw", "l2"):
                    distributions = {}
                    for model, matrix in matrices.items():
                        values = matrix if space == "raw" else layer_targets(matrix)
                        estimates = []
                        for layer in values.unbind(1):
                            grams = centered_gram(layer)
                            ranks = spectral_draws(grams, bootstrap, layer.shape[-1])[
                                "normalized_effective_rank"
                            ]
                            estimates.append(torch.tensor(ranks, dtype=torch.double))
                        distributions[model] = torch.stack(estimates).mean(dim=0)
                    a, b = (
                        sum(distributions[model] for model in PAIRS[pair]) / 2
                        for pair in ("A", "B")
                    )
                    site_rows[space] = {
                        "A_median_bootstrap": float(a.median()),
                        "B_median_bootstrap": float(b.median()),
                        "B_minus_A_ci95": interval(b - a),
                    }
                similarity = {}
                for pair, (x, y) in PAIRS.items():
                    a = [centered_gram(layer) for layer in matrices[x].unbind(1)]
                    b = [centered_gram(layer) for layer in matrices[y].unbind(1)]
                    similarity[pair] = {
                        "mean_layer_diagonal": float(
                            torch.stack(
                                [gram_cka(left, right) for left, right in zip(a, b, strict=True)]
                            ).mean()
                        ),
                        "mean_shuffled_diagonal": float(
                            torch.stack(
                                [
                                    gram_cka(left, resample_gram(right, shuffled)).mean()
                                    for left, right in zip(a, b, strict=True)
                                ]
                            ).mean()
                        ),
                    }
                domains[name]["sites"][site] = {**site_rows, "cka": similarity}
        results[domain] = domains
    return {
        "input_sha256": sha256(cache / "analysis" / "measurements.json"),
        "draws": 64,
        "results": results,
        "smol_layer11_energy": first_position_energy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.cache))


if __name__ == "__main__":
    main()
