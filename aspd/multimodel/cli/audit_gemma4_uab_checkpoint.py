"""Read-only held-out and physical-factor audit for the Gemma 4 UAB checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch
from torch.distributed.checkpoint import FileSystemReader, load

OWNERS = ("reference", "target")
MODES = ("delta", "full", "shared", "zero", "svd_32")
SUFFICIENT_STATS = (
    "error_squared_norm", "native_squared_norm", "reconstructed_squared_norm", "inner_product"
)
MATRIX = re.compile(r"L([0-9]+)\.(q|k|v|o|mlp_gate|mlp_up|mlp_down)")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verified_json(path: Path, expected: str) -> Any:
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Digest mismatch: {path}")
    return json.loads(raw)


def delta_metrics(records: list[dict[str, float]]) -> dict[str, float | None]:
    error, native, predicted, inner = (
        math.fsum(record[key] for record in records) for key in SUFFICIENT_STATS
    )
    scale = math.sqrt(native) * math.sqrt(predicted)
    return {
        "relative_squared_error": error / native if native else None,
        "cosine": inner / scale if scale else None,
        "native_energy": native,
        "predicted_energy": predicted,
        "squared_error": error,
    }


def document_bootstrap(rows: dict[str, list[dict]], draws: list[list[int]]) -> dict:
    totals = [
        [math.fsum(record[k] for record in rows[doc]) for k in SUFFICIENT_STATS]
        for doc in sorted(rows)
    ]
    samples = []
    for draw in draws:
        error, native, predicted, dot = (math.fsum(totals[i][k] for i in draw) for k in range(4))
        if native > 0 and predicted > 0:
            samples.append((error / native, dot / math.sqrt(native * predicted)))
    result = {"draws": len(draws), "resolved_draws": len(samples), "documents": len(rows)}
    for i, key in enumerate(("relative_squared_error_95", "cosine_95")):
        valid = sorted(sample[i] for sample in samples)
        result[key] = [valid[int((len(valid) - 1) * q)] for q in (0.025, 0.975)] if valid else None
    return result


def summarize_pools(raw: dict, layers: list[int]) -> dict:
    matrices: dict[str, dict] = {}
    sites = defaultdict(list)
    health = defaultdict(list)
    logits = defaultdict(list)
    grouped = defaultdict(list)
    by_document = defaultdict(lambda: defaultdict(list))
    documents: dict[str, str] = {}
    document_entries = 0
    domains = defaultdict(set)
    anchor_pool_hashes = set()
    for pool in raw["pools"]:
        doc_ids = pool["document_ids"]
        doc_domains = pool["document_domains"]
        require(len(doc_ids) == len(doc_domains), "Document/domain length mismatch")
        require(len(set(doc_ids)) == len(doc_ids), "Document repeated within held-out pool")
        require(pool["ordered_anchors_sha256"] not in anchor_pool_hashes, "Repeated anchor pool")
        anchor_pool_hashes.add(pool["ordered_anchors_sha256"])
        document_entries += len(doc_ids)
        for doc_id, domain in zip(doc_ids, doc_domains, strict=True):
            require(documents.setdefault(doc_id, domain) == domain, "Inconsistent document domain")
            domains[domain].add(doc_id)
        require(tuple(owner["model"] for owner in pool["models"]) == OWNERS, "Unexpected owner order")
        reference, target = pool["models"]
        require(reference["shared_support_sha256"] == target["shared_support_sha256"], "Support mismatch")
        require(reference["gate_diagnostics"] == target["gate_diagnostics"], "Gate statistics mismatch")
        for bank, row in reference["gate_diagnostics"].items():
            health[bank].append(row)
        for owner in (reference, target):
            model = owner["model"]
            logits[model].extend(owner["logit_faithfulness"])
            for key, fvu in owner["activation_fvu"].items():
                bank, model_key, slot = key.split("/")
                require(model_key == model, "Activation owner mismatch")
                layer = layers[int(slot.removeprefix("window_"))]
                sites[(model, layer, bank)].append(fvu)
            for key, fvu in owner["internal_fvu"].items():
                model_key, matrix = key.split(".", 1)
                require(model_key == model and MATRIX.fullmatch(matrix) is not None, "Invalid physical key")
                bank = owner["internal_banks"][key]
                row = matrices.setdefault(matrix, {"bank": bank, "internal": defaultdict(list)})
                require(row["bank"] == bank, "Physical bank mismatch")
                row["internal"][model].append(fvu)

        for matrix, row in pool["parameter_delta"].items():
            require(matrices[matrix]["bank"] == row["bank"], "Delta bank mismatch")
            for inputs, modes in row["reference_inputs"].items():
                for mode in MODES:
                    records = modes[mode]
                    require(len(records) == len(doc_ids), "Missing document delta statistics")
                    grouped[(matrix, inputs, mode, "all")].extend(records)
                    for doc_id, domain, record in zip(doc_ids, doc_domains, records, strict=True):
                        grouped[(matrix, inputs, mode, domain)].append(record)
                        if mode == "delta":
                            by_document[matrix, inputs][doc_id].append(record)

    model_logits = {}
    for owner, records in logits.items():
        rows = sum(record["next_token_rows"] for record in records)
        model_logits[owner] = {
            "rows": rows,
            "kl": math.fsum(record["kl_native_to_reconstructed_sum"] for record in records) / rows,
            "argmax_agreement": sum(record["argmax_agreement_count"] for record in records) / rows,
        }
    rng = random.Random(81208)
    bootstrap_draws = [rng.choices(range(len(documents)), k=len(documents)) for _ in range(2000)]
    matrix_rows = []
    for matrix, values in sorted(matrices.items()):
        active = MATRIX.fullmatch(matrix)
        assert active is not None
        layer = int(active[1])
        bank = values["bank"]
        matrix_rows.append({
            "matrix": matrix,
            "layer": layer,
            "projection": active[2],
            "bank": bank,
            "internal_fvu_pool_mean": {owner: mean(values["internal"][owner]) for owner in OWNERS},
            "activation_fvu_pool_mean": {owner: mean(sites[owner, layer, bank]) for owner in OWNERS},
            "delta_bootstrap": {
                owner: document_bootstrap(by_document[matrix, owner], bootstrap_draws)
                for owner in OWNERS
            },
            "delta": {
                inputs: {
                    cohort: {mode: delta_metrics(grouped[matrix, inputs, mode, cohort]) for mode in MODES}
                    for cohort in ("all", *sorted(domains))
                }
                for inputs in OWNERS
            },
        })

    return {
        "documents": len(documents),
        "document_pool_entries": document_entries,
        "documents_by_domain": {domain: len(ids) for domain, ids in sorted(domains.items())},
        "pools": len(raw["pools"]),
        "logit_faithfulness": model_logits,
        "health": {
            bank: {
                "per_pool": rows,
                "per_pool_effective_size_mean": mean(row["effective_dictionary_size_in_pool"] for row in rows),
                "per_pool_effective_size_median": median(row["effective_dictionary_size_in_pool"] for row in rows),
                "global_effective_size": None,
                "global_top_10_share": None,
                "global_fired_fraction": None,
            }
            for bank, rows in health.items()
        },
        "matrices": matrix_rows,
    }


def factor_statistics(reference_u, reference_v, target_u, target_v) -> torch.Tensor:
    """Column order is owner norms, difference norm, and signed operator cosine."""
    norms_ref = torch.linalg.vector_norm(reference_u, dim=1) * torch.linalg.vector_norm(reference_v, dim=1)
    norms_target = torch.linalg.vector_norm(target_u, dim=1) * torch.linalg.vector_norm(target_v, dim=1)
    inner = (reference_u * target_u).sum(dim=1) * (reference_v * target_v).sum(dim=1)
    energy = norms_ref.square() + norms_target.square() - 2 * inner
    cosine = inner / (norms_ref * norms_target)
    return torch.stack((norms_ref, norms_target, energy.clamp_min(0).sqrt(), cosine.clamp(-1, 1)), dim=1)


def verify_checkpoint(checkpoint: Path) -> tuple[dict, str, list[tuple[FileSystemReader, Any, dict]]]:
    checksum = read_json(checkpoint / "COMPLETE")["manifest_sha256"]
    manifest = verified_json(checkpoint / "manifest.json", checksum)
    require(manifest["status"] == "COMPLETE" and manifest["world_size"] == len(OWNERS), "Unexpected checkpoint")
    readers = []
    for rank, owner in enumerate(OWNERS):
        label = f"rank-{rank:05d}"
        root = checkpoint / label
        sidecar = verified_json(root / "sidecar.json", manifest["rank_sidecar_sha256"][label])
        require(sidecar["model_key"] == owner and sidecar["step"] == manifest["step"], "Owner or step mismatch")
        payload = verified_json(root / "payload_sha256.json", manifest["rank_payload_manifest_sha256"][label])
        require(digest(root / "dcp/.metadata") == manifest["rank_dcp_metadata_sha256"][label], "Bad DCP metadata")
        reader = FileSystemReader(root / "dcp")
        readers.append((reader, reader.read_metadata(), payload))
    return manifest, checksum, readers


def read_checkpoint_tensors(entry, names, checked: set[Path]) -> dict[str, torch.Tensor]:
    reader, metadata, payload = entry
    names = tuple(names)
    for key, info in metadata.storage_data.items():
        if key.fqn in names:
            path = reader.path / info.relative_path
            if path not in checked:
                require(digest(path) == payload[info.relative_path], f"Bad checkpoint payload {path.name}")
                checked.add(path)
    tensors = {
        name: torch.empty(metadata.state_dict_metadata[name].size, dtype=metadata.state_dict_metadata[name].properties.dtype)
        for name in names
    }
    load(tensors, storage_reader=reader, no_dist=True)
    return tensors


def read_factors(entry, owner: str, matrix: str, checked: set[Path]) -> list[torch.Tensor]:
    physical = f"model.matrix_bank.components.{owner}__dot__{matrix.replace('.', '__dot__')}"
    names = [f"{physical}.{axis}" for axis in ("U", "V")]
    return list(read_checkpoint_tensors(entry, names, checked).values())


def scan(readers, requested: list[str], quality: dict, partition: dict) -> tuple[list, list, int]:
    checked: set[Path] = set()
    summaries = []
    candidates = []
    index = {row["matrix"]: row for row in quality["matrices"]}
    for matrix in requested:
        bank = index[matrix]["bank"]
        r_u, r_v = read_factors(readers[0], "reference", matrix, checked)
        t_u, t_v = read_factors(readers[1], "target", matrix, checked)
        require(r_u.shape == t_u.shape and r_v.shape == t_v.shape, "Unmatched owner factor shape")
        values = torch.cat([
            factor_statistics(*(tensor[start:start + 128].double() for tensor in (r_u, r_v, t_u, t_v)))
            for start in range(0, r_u.shape[0], 128)
        ])
        require(torch.isfinite(values[:, :3]).all().item(), "Nonfinite factor norm")
        split = set(partition[bank])
        require(len(split) == 2048 and all(0 <= i < len(values) for i in split), "Unexpected Delta partition")
        for group, ids in (
            ("delta", sorted(split)), ("shared", sorted(set(range(len(values))) - split))
        ):
            selected = values[ids]
            quantiles = torch.tensor([0.5, 0.9, 0.99], dtype=selected.dtype)
            summaries.append({
                "matrix": matrix, "bank": bank, "partition": group, "ids_measured": len(ids),
                "operator_delta_norm_quantiles": selected[:, 2].quantile(quantiles).tolist(),
                "reference_norm_quantiles": selected[:, 0].quantile(quantiles).tolist(),
                "target_norm_quantiles": selected[:, 1].quantile(quantiles).tolist(),
                "negative_operator_cosine_count": int((selected[:, 3] < 0).sum()),
                "undefined_operator_cosine_count": int((~torch.isfinite(selected[:, 3])).sum()),
            })
            ranked = sorted(ids, key=lambda i: (-values[i, 2].item(), i))
            for order, i in enumerate(ranked[:10], start=1):
                ref, target, distance, cosine = values[i].tolist()
                candidates.append({
                    "id": f"{bank.upper()}-{i}", "component": i, "matrix": matrix, "bank": bank,
                    "partition": group, "within_matrix_partition_rank": order,
                    "reference_operator_norm": ref, "target_operator_norm": target,
                    "operator_delta_norm": distance, "operator_cosine": cosine if math.isfinite(cosine) else None,
                })
        print(f"{matrix}: {len(values)} components, {len(checked)} verified shards", flush=True)
    return summaries, candidates, len(checked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--heldout", required=True, type=Path)
    parser.add_argument("--heldout-sha256", required=True)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--matrices", nargs="+", default=["L16.k", "L16.o", "L23.k", "L23.o"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Refusing to replace an existing audit")
    require(len(set(args.matrices)) == len(args.matrices), "Repeated matrix")
    torch.set_num_threads(1)
    checkpoint = args.run_dir / "checkpoints" / f"step-{args.step:09d}"
    manifest, checkpoint_digest, readers = verify_checkpoint(checkpoint)
    run = read_json(args.run_dir / "run_manifest.json")
    benchmark = read_json(args.run_dir / "benchmark_report.json")
    raw = verified_json(args.heldout, args.heldout_sha256)
    require(
        raw["checkpoint_manifest_sha256"] == checkpoint_digest
        and raw["training_git_sha"] == run["git_sha"] == benchmark["git_sha"]
        and raw["optimizer_steps"] == args.step == manifest["step"] == benchmark["optimizer_steps"]
        and benchmark["model_revisions"] == run["model_revisions"]
        and raw["split"] == "validation"
        and tuple(run["model_order"]) == OWNERS,
        "Run, checkpoint or held-out identity mismatch",
    )
    layers = run["selected_layers"]["reference"]
    require(layers == run["selected_layers"]["target"], "Unmatched layers")
    quality = summarize_pools(raw, layers)
    require(quality["pools"] == raw["pool_count"], "Pool count mismatch")
    require(2 * len(quality["matrices"]) == run["logical_target_count"], "Matrix count mismatch")
    by_partition, candidates, shard_count = scan(
        readers, args.matrices, quality, run["runtime"]["delta_aspd"]["delta_indices"]
    )
    result = {
        "schema_version": 1,
        "checkpoint": {
            "training_job": run["slurm_job_id"], "step": args.step, "training_commit": run["git_sha"],
            "manifest_sha256": checkpoint_digest, "revisions": run["model_revisions"],
            "layers": layers, "exposures": benchmark["accepted_exposures"],
            "native_matrices": run["logical_target_count"], "checkpoint_bytes": manifest["bytes_before_manifest"],
        },
        "heldout": {
            "sha256": args.heldout_sha256, "evaluator_commit": raw["git_sha"],
            "population_sha256": raw["population_sha256"], **quality,
        },
        "factor_audit": {"matrices": args.matrices, "partitions": by_partition, "shortlist": candidates, "verified_shards": shard_count},
        "behavior_associations": None,
        "measured_subgraphs": None,
        "exact_interventions": None,
    }
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
