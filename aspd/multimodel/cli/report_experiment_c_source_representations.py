"""Analyze immutable Experiment C inference caches and export measured figure data."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.experiment_c_source_representations import (
    DOMAINS,
    ORDER,
    SITES,
    read,
    write,
)
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.source_representation import (
    aligned_cka,
    block_cka,
    centered,
    centered_gram,
    diversity,
    document_design,
    gram_cka,
    interval,
    quantiles,
    resample_gram,
    spectral_draws,
)

PAIRS = {"A": ORDER[:2], "B": ORDER[2:]}


def layer_targets(tensor):
    """The existing target is L2-normalized individually over each layer's d axis."""
    x = tensor.float()
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-6)


def precision_canary(pools, device):
    errors = []
    for index, native in enumerate(pools):
        for site in SITES:
            chosen = {
                model: native[model][site][::16, (index + 3) % 8].to(device) for model in ORDER
            }
            for model, activation in chosen.items():
                for space, matrix in (("raw", activation), ("l2", layer_targets(activation))):
                    docs = torch.arange(len(matrix), device=device)
                    a, b = (diversity(matrix, docs, reference=ref) for ref in (False, True))
                    errors.append(
                        {
                            "pool": index,
                            "model": model,
                            "site": site,
                            "space": space,
                            "effective_rank_relative_error": abs(
                                a["effective_rank"] / b["effective_rank"] - 1
                            ),
                            "stable_rank_relative_error": abs(
                                a["stable_rank"] / b["stable_rank"] - 1
                            ),
                            "max_top_variance_absolute_error": max(
                                abs(a["top_variance"][k] - b["top_variance"][k])
                                for k in a["top_variance"]
                            ),
                        }
                    )
            for pair, (x, y) in PAIRS.items():
                error = abs(
                    float(
                        aligned_cka(chosen[x].float(), chosen[y].float())
                        - aligned_cka(chosen[x].double(), chosen[y].double())
                    )
                )
                errors.append(
                    {"pool": index, "site": site, "pair": pair, "cka_absolute_error": error}
                )
    for row in errors:
        for key, value in row.items():
            if key.endswith("_error") and not value <= (0.002 if "relative" in key else 0.0002):
                raise FloatingPointError(f"FP32 vs FP64 precision canary failed at {row}")
    return {"status": "PASS", "tf32": False, "anchor_subset_per_pool": 128, "comparisons": errors}


def site_matrices(pools, key, site, device):
    return torch.cat([pool["native"][key][site] for pool in pools]).to(device)


def spectrum_rows(matrix, docs, boot_rows, draws, header):
    full = diversity(matrix, docs)
    gram = centered_gram(matrix[boot_rows])
    document_draws = spectral_draws(gram, draws, matrix.shape[1])
    estimate = diversity(matrix[boot_rows], docs[boot_rows])
    keep = ("effective_rank", "normalized_effective_rank", "stable_rank")
    full["document_subsample"] = {
        "anchors": len(boot_rows),
        "draws": len(draws),
        "available_dimension": estimate["available_dimension"],
        "centers": {key: estimate[key] for key in keep},
        "intervals": {key: interval(document_draws[key]) for key in keep},
    }
    return {**header, **full}, document_draws["normalized_effective_rank"]


def measure_similarity(matrices, sampled, draws, shuffle, layers):
    positioned = {k: centered(x.flatten(1).float()) for k, x in matrices.items()}
    cov = {k: x.mT @ x for k, x in positioned.items()}
    result = {}
    for key in matrices:
        x = positioned[key]
        width = matrices[key].shape[-1]
        result[f"within/{key}"] = {
            **block_cka(x, x, width, width, cov[key], cov[key]),
            "left_layers": layers[key],
            "right_layers": layers[key],
        }
    diag_draws = {}
    for pair, (a, b) in PAIRS.items():
        x, y = matrices[a], matrices[b]
        estimate = block_cka(positioned[a], positioned[b], x.shape[-1], y.shape[-1], cov[a], cov[b])
        # The fixed document subset is shared by the matched estimate, the null,
        # and all contrasts. Each null moves the entire vector of anchor positions.
        gx = [centered_gram(m) for m in x[sampled].unbind(1)]
        gy = [centered_gram(m) for m in y[sampled].unbind(1)]
        gx.append(centered_gram(x[sampled].flatten(1)))
        gy.append(centered_gram(y[sampled].flatten(1)))
        sample_cka = [[float(gram_cka(left, right)) for right in gy] for left in gx]
        null_y = [resample_gram(g, shuffle) for g in gy]
        null = [[float(gram_cka(left, right).mean()) for right in null_y] for left in gx]
        diagonal = [
            gram_cka(resample_gram(left, draws), resample_gram(right, draws))
            for left, right in zip(gx, gy, strict=True)
        ]
        diag_draws[pair] = torch.stack(diagonal[:-1]).mean(0)
        result[f"cross/{pair}"] = {
            **estimate,
            "left_layers": layers[a],
            "right_layers": layers[b],
            "subsample_matched": [row[:-1] for row in sample_cka[:-1]],
            "subsample_shuffled": [row[:-1] for row in null[:-1]],
            "subsample_matched_concat": sample_cka[-1][-1],
            "subsample_shuffled_concat": null[-1][-1],
            "subsample_diagonal_ci95": [interval(item) for item in diagonal[:-1]],
            "subsample_concat_ci95": interval(diagonal[-1]),
            "subsample_mean_diagonal_ci95": interval(diag_draws[pair]),
            "subsample_matched_same_position_mean": sum(sample_cka[i][i] for i in range(8)) / 8,
            "subsample_shuffled_same_position_mean": sum(null[i][i] for i in range(8)) / 8,
        }
    result["contrast"] = {
        "B_minus_A_mean_diagonal_ci95": interval(diag_draws["B"] - diag_draws["A"]),
        "subsample_anchors": len(sampled),
        "draws": len(draws),
    }
    return result


def concentration(counts):
    probabilities = counts.double() / counts.sum()
    top = probabilities.sort(descending=True).values
    return {
        "effective_dictionary_size": float(
            torch.exp(-torch.special.xlogy(probabilities, probabilities).sum())
        ),
        "top1_share": float(top[:82].sum()),
        "top10_share": float(top[:820].sum()),
        "selected_features": int((counts > 0).sum()),
        "total_selections": int(counts.sum()),
    }


def feature_separation(details, counts):
    frequent = counts.topk(82).indices
    rare = counts <= torch.quantile(counts.float(), 0.25)
    result = {}
    for name in ("raw", "normalized"):
        means = torch.tensor([pool[f"{name}_mean"] for pool in details], dtype=torch.float64)
        within = torch.tensor([pool[f"{name}_variance"] for pool in details], dtype=torch.float64)
        overall_mean = means.mean(0)
        overall_variance = within.mean(0) + means.var(dim=0, unbiased=False)
        result[name] = {
            label: {
                "features": len(overall_mean[indices]),
                "mean_logit_quantiles": quantiles(overall_mean[indices]),
                "across_anchor_variance_quantiles": quantiles(overall_variance[indices]),
            }
            for label, indices in (
                ("top82_frequent", frequent),
                ("bottom_quartile_with_ties", rare),
            )
        }
    return result


def concentration_bootstrap(site_pools):
    rng = torch.Generator().manual_seed(312)
    replicas = sum(
        pool["counts_by_document"][
            torch.randint(
                len(pool["counts_by_document"]),
                (256, len(pool["counts_by_document"])),
                generator=rng,
            )
        ].sum(1)
        for pool in site_pools
    )
    metrics = [concentration(row) for row in replicas]
    return {
        key: interval([row[key] for row in metrics])
        for key in ("effective_dictionary_size", "top1_share", "top10_share")
    }


def summarize_checkpoints(pools, docs, sampled, draws, domain, device):
    output = {}
    for checkpoint in pools[0]["checkpoints"]:
        output[checkpoint] = {}
        for site in SITES:
            site_pools = [p["checkpoints"][checkpoint][site] for p in pools]
            traces = {}
            for key in site_pools[0]["traces"]:
                tensor = torch.cat([p["traces"][key] for p in site_pools]).to(device)
                item, _ = spectrum_rows(tensor, docs, sampled, draws, {"stage": key})
                traces[key] = item
            details = [p["details"] for p in site_pools]
            count_rows = torch.tensor([p["counts"] for p in details])
            counts = count_rows.sum(0)
            frequencies = counts / sum(
                p["traces"]["shared/readout_input"].shape[0] for p in site_pools
            )
            output[checkpoint][site] = {
                "domain": domain,
                "stage_spectra": traces,
                "pools": details,
                "concentration": concentration(counts),
                "conditional_on_observed_pool_support_document_ci95": concentration_bootstrap(
                    site_pools
                ),
                "mean_positive_selections_per_anchor": int(counts.sum()) / len(docs),
                "feature_frequency_quantiles": quantiles(frequencies),
                "pool_concentration": [concentration(row) for row in count_rows],
                "frequent_versus_rare": feature_separation(details, counts),
            }
    return output


def analyze(root, output, device):
    started = time.monotonic()
    receipts = [read(root / f"pool-{index:02d}.json") for index in range(16)]
    provenance = read(root / "provenance.json")
    if (
        read(root / "canary.json")["status"] != "PASS"
        or read(root / "inference.json")["status"] != "complete"
        or len({row["anchor_id"] for pool in receipts for row in pool["rows"]}) != 32_768
    ):
        raise ValueError("the four-model assay needs 16 verified complete pools")
    pools = []
    for index, receipt in enumerate(receipts):
        path = root / f"pool-{index:02d}.pt"
        if sha256(path) != receipt["tensor_sha256"]:
            raise ValueError(f"cache checksum mismatch for pool {index}")
        pools.append(torch.load(path, weights_only=True, map_location="cpu"))
    layers = {
        key: value["selected_layers_zero_based"] for key, value in provenance["models"].items()
    }
    result = {
        "diversity": [],
        "similarity": {},
        "checkpoints": {},
        "documents": {},
        "contrasts": {},
        "provenance": provenance,
    }
    for domain in DOMAINS:
        indices = [i for i, receipt in enumerate(receipts) if receipt["domain"] == domain]
        domain_pools = [pools[i] for i in indices]
        doc_labels, pool_ids = [], []
        for i in indices:
            labels = [row["document_id"] for row in receipts[i]["rows"]]
            doc_labels.extend(labels)
            pool_ids.extend([i] * len(labels))
        _, docs = torch.unique(
            torch.tensor([int(doc[:15], 16) for doc in doc_labels]), return_inverse=True
        )
        result["documents"][domain] = {
            "anchors": len(doc_labels),
            "documents": len(set(doc_labels)),
        }
        sampled, draws, shuffle = [
            x.to(device)
            for x in document_design(
                doc_labels,
                pool_ids,
                rows_per_document=2,
                draws=64,
            )
        ]
        result["similarity"][domain] = {}
        rank_draws = {}
        for site in SITES:
            matrices = {key: site_matrices(domain_pools, key, site, device) for key in ORDER}
            result["similarity"][domain][site] = measure_similarity(
                matrices, sampled, draws, shuffle, layers
            )
            for model, native in matrices.items():
                for space, x in (("raw", native), ("l2", layer_targets(native))):
                    boot = []
                    for layer_idx, matrix in enumerate((*x.unbind(1), x.flatten(1))):
                        row, samples = spectrum_rows(
                            matrix,
                            docs.to(device),
                            sampled,
                            draws,
                            {
                                "model": model,
                                "site": site,
                                "domain": domain,
                                "space": space,
                                "layer": layers[model][layer_idx] if layer_idx < 8 else "concat",
                            },
                        )
                        result["diversity"].append(row)
                        if layer_idx < 8:
                            boot.append(samples)
                    rank_draws[(model, site, space)] = torch.tensor(boot).mean(0)
            print(f"Measured full-cohort spectra and CKA {domain} {site}", flush=True)
        result["contrasts"][domain] = {}
        for space in ("raw", "l2"):
            a = {s: sum(rank_draws[(k, s, space)] for k in ORDER[:2]) / 2 for s in SITES}
            b = {s: sum(rank_draws[(k, s, space)] for k in ORDER[2:]) / 2 for s in SITES}
            result["contrasts"][domain][space] = {
                "B_minus_A_normalized_rank_ci95": {s: interval(b[s] - a[s]) for s in SITES},
                "B_mid_minus_pre_normalized_rank_ci95": interval(b["mid"] - b["pre"]),
                "mid_specificity_interaction_ci95": interval(
                    (b["mid"] - a["mid"]) - (b["pre"] - a["pre"])
                ),
            }
        result["checkpoints"][domain] = summarize_checkpoints(
            domain_pools, docs.to(device), sampled, draws, domain, device
        )
    result["seconds"] = time.monotonic() - started
    output.mkdir(parents=True, exist_ok=False)
    write(output / "measurements.json", result)
    with (output / "diversity.csv").open("x", newline="") as handle:
        table = csv.DictWriter(
            handle,
            fieldnames=[
                "domain",
                "model",
                "site",
                "layer",
                "space",
                "row_count",
                "width",
                "available_dimension",
                "effective_rank",
                "normalized_effective_rank",
                "stable_rank",
                "cross_document_cosine",
                "common_mean_energy",
            ],
            extrasaction="ignore",
        )
        table.writeheader()
        table.writerows(result["diversity"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    analyze(args.cache, args.output, torch.device("cuda"))


if __name__ == "__main__":
    main()
