"""Measure all covered physical ASPD matrices at every exact context anchor."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.discovery.open_ended_cache import jsonl, open_manifest, seal, sha, write_json
from aspd.multimodel.discovery.open_ended_data import CANARY, pack, prefix_pool_records
from aspd.multimodel.discovery.open_ended_measure import ablate, measure_batch, native_scores, sparse_support
from aspd.multimodel.posthoc.artifacts import require_complete
from aspd.multimodel.posthoc.ids import SITES
from aspd.multimodel.posthoc.importance import ImportanceTable
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import MODEL_ORDER, merge_task_and_background, task_pool_from_verified
from aspd.multimodel.v3.production_stream import AlignedAnchorPool


def audit_ablations(rows, settings):
    result = {}
    for model in MODEL_ORDER:
        own = [r for r in rows if r["model"] == model]
        resolved = [r for r in own if abs(r["ablation_delta"]) >= settings["floor_multiplier"] * r["floor"]]
        predicted = [r["prediction_ablation"] for r in resolved]
        actual = [r["ablation_delta"] for r in resolved]
        central = [r["central_difference"] for r in resolved]
        corr = float(spearmanr(predicted, actual).statistic) if len(resolved) >= 2 else float("nan")
        local_corr = float(spearmanr(-np.array(predicted), central).statistic) if len(resolved) >= 2 else float("nan")
        sign = float(np.mean(np.sign(predicted) == np.sign(actual))) if resolved else 0.
        result[model] = {
            "count": len(own), "resolved": len(resolved), "same_sign": sign,
            "ablation_spearman": corr if np.isfinite(corr) else None,
            "central_difference_spearman": local_corr if np.isfinite(local_corr) else None,
            "positive_attribution_count": sum(r["gradient_times_write"] > 0 for r in own),
            "matrices": dict(Counter(r["matrix"] for r in own)),
            "qualified": bool(len(resolved) >= settings["min_resolved_fraction"] * max(1, len(own))
                              and sign >= settings["min_same_sign"] and corr >= settings["min_spearman"]),
        }
    return result


def choose_background(manifest, split):
    pools = sorted(manifest["artifacts"])
    lane = ("canary", "discovery", "development").index(split)
    selected = pools[lane::3]
    if not selected:
        raise ValueError("no independent background pool in this split lane")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "prepared", "background", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--split", choices=("canary", "discovery", "development"), required=True)
    parser.add_argument("--canary", type=Path, help="sealed and qualified independent canary profile")
    parser.add_argument("--reuse-support", type=Path, help="reuse sealed native support on the exact same canary cohort")
    parser.add_argument("--part-index", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--output-budget-bytes", type=int, required=True)
    args = parser.parse_args()
    settings, reference = read_contract(args.config)
    started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    name = args.split + ".jsonl"
    prepared, prepared_sha = open_manifest(args.prepared, [name])
    rows = list(jsonl(args.prepared / name))
    if any(r["example"]["split"] != args.split for r in rows) or len({r["document"]["id"] for r in rows}) != len(rows):
        raise ValueError("invalid document-disjoint prepared split")
    if len(rows) != prepared["split_sizes"][args.split]:
        raise ValueError("measured split count differs from prepared contract")
    calibrate = args.split == "canary"
    if not 0 <= args.part_index < args.parts or calibrate and args.parts != 1:
        raise ValueError("invalid complete-pool partition")
    full_samples = len(rows)
    planned_pools = list(enumerate(pack(rows, settings["task_anchor_budget"])))
    groups = [group for group in planned_pools if group[0] % args.parts == args.part_index]
    rows = [row for _, group in groups for row in group]
    widened = settings.get("projection_precision", "native-bfloat16") == "widened-float32"
    support_source = None
    if args.reuse_support is not None:
        if not calibrate:
            raise ValueError("cached support reuse is only configured for the canary")
        source, support_source = open_manifest(args.reuse_support)
        if source["prepared_sha256"] != prepared_sha or source["checkpoint_sha256"] != reference["checkpoint_manifest_sha256"]:
            raise ValueError("incompatible cached native gate support")
    canary_hash = None
    if calibrate and len(rows) != CANARY:
        raise ValueError("the numerical canary must use 256 samples")
    if not calibrate:
        if args.canary is None:
            raise ValueError("scale profiling requires an independent qualified canary")
        prior, canary_hash = open_manifest(args.canary, ["summary.json"])
        summary = json.loads((args.canary / "summary.json").read_text())
        if not summary["canary_qualified"] or prior["checkpoint_sha256"] != reference["checkpoint_manifest_sha256"] or prior["config_sha256"] != sha(args.config):
            raise ValueError("no compatible passing canary")
        if set(prior["document_ids"]) & {r["document"]["id"] for r in rows}:
            raise ValueError("calibration documents overlap with research split")
    bg, background_sha = open_manifest(args.background, [])
    background = choose_background(bg, args.split)
    if (bg["checkpointSha256"] != reference["checkpoint_manifest_sha256"]
        or tuple(bg["streamProvenance"]["model_order"]) != MODEL_ORDER
        or (bg["streamProvenance"]["dataset_id"], bg["streamProvenance"]["dataset_revision"])
            != (prepared["dataset_id"], prepared["dataset_revision"])
        or bg["streamProvenance"]["selected_split"] != "validation"):
        raise ValueError("background does not match the checkpoint and held-out corpus")
    importance_root = require_complete(Path(reference["components"]["reference_posthoc_root"]), "importance")
    importance = ImportanceTable.load(importance_root)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    backend = V31CheckpointBackend(backend_options(reference), work_dir=args.output / "stream_state")
    if bg["streamProvenance"]["tokenizer_revisions"] != {m: backend.registry[m].tokenizer_revision for m in MODEL_ORDER}:
        raise ValueError("background tokenizer revisions differ")
    by_site = {site: [m for key in MODEL_ORDER for m in sorted(backend.factors(key)) if m.site == site] for site in SITES}
    matrix_count = sum(map(len, by_site.values()))
    if matrix_count != 168 or any(importance[m].sigma <= 0 for bank in by_site.values() for m in bank):
        raise ValueError("expected valid normalization for all 168 covered matrices")
    anchor_count = sum(len(r["alignment"]["anchors"]) for r in rows)
    # Capacity check covers the uncompressed sparse values, metadata and temporary output.
    estimate = anchor_count * (32 * matrix_count * 8 + 3000) + 40_000_000
    if estimate > args.output_budget_bytes:
        raise ValueError(f"output estimate {estimate} exceeds budget {args.output_budget_bytes}")
    matrices = dict(by_site)
    norms = {site: np.stack([
        (backend.factors(m.model)[m][0].norm(dim=-1) / importance[m].sigma).cpu().numpy()
        for m in bank
    ]) for site, bank in matrices.items()}
    np.savez_compressed(args.output / "normalization.npz", **norms)
    write_json(args.output / "matrix_registry.json", {site: [m.key for m in bank] for site, bank in matrices.items()})
    files = ["normalization.npz", "matrix_registry.json"]
    shard_index, ablations = [], []
    totals = {m.key: np.zeros(4) for bank in matrices.values() for m in bank}
    document_index = 0
    coverage = {m: {"native_tokens": 0, "measured_tokens": 0} for m in MODEL_ORDER}
    background_used = set()
    numerical_drift = {m: [] for m in MODEL_ORDER}
    for shard, examples in groups:
        t0 = time.monotonic()
        task = task_pool_from_verified(list(prefix_pool_records(examples)), mechanism="open-ended-discovery")
        bg_file = background[shard % len(background)]
        bg_path = args.background / bg_file
        if bg_file not in background_used:
            if sha(bg_path) != bg["artifacts"][bg_file]:
                raise ValueError(f"background hash mismatch: {bg_file}")
            background_used.add(bg_file)
        with gzip.open(bg_path, "rt") as file:
            companion = AlignedAnchorPool.from_payload(json.load(file))
        if set(companion.document_ids) & {entry["document"]["id"] for entry in examples}:
            raise ValueError("background document overlaps with target")
        merged = merge_task_and_background(task, companion, pool_anchors=settings["pool_anchors"])
        if args.reuse_support is not None:
            old_name = f"shard-{shard:04d}.npz"
            old_rows = json.loads((args.reuse_support / f"shard-{shard:04d}.json").read_text())
            if [r["alignment"]["anchors"] for r in old_rows] != [r["alignment"]["anchors"] for r in examples]:
                raise ValueError("cached support exact-anchor order differs")
            with np.load(args.reuse_support / old_name) as data:
                support = {}
                for site in SITES:
                    offsets = data[site + "_offsets"]
                    support[site] = (np.arange(task.anchor_count).repeat(np.diff(offsets)),
                                     data[site + "_ids"], offsets, data[site + "_activation"])
        else:
            encoded = backend.encode_aligned_pool(merged)
            if any(int(encoded.pool.gates[site].sum()) != 2048 * 32 for site in SITES):
                raise ValueError("joint BatchTopK active totals differ")
            support = {site: sparse_support(encoded.pool.gates[site][:task.anchor_count].numpy(),
                                            encoded.continuous[site][:task.anchor_count].float().numpy())
                       for site in SITES}
        metadata = [{**row, "confidence": {}, "objective": {}} for row in examples]
        arrays = {
            "anchor_offsets": np.cumsum([0] + [len(r["alignment"]["anchors"]) for r in examples]),
            **{site + "_" + key: support[site][i].astype(dtype) for site in SITES
               for i, key, dtype in ((1, "ids", "uint16"), (2, "offsets", "int32"), (3, "activation", "float32"))},
        }
        for model in MODEL_ORDER:
            own = {m.key: [[], []] for m in backend.factors(model)}
            stride = settings["batch_size"]
            native = backend.source_model(model)
            native_baseline = []
            if widened:
                if calibrate:
                    for first in range(0, len(examples), stride):
                        native_baseline.extend(native_scores(backend, model, examples[first:first+stride]))
                # Native BatchTopK ran first. Widen the original BF16 weights exactly for
                # downstream measurement, restore the original dtype before the next pool.
                native.float()
            for start in range(0, len(examples), stride):
                batch = examples[start:start + stride]
                alo, ahi = arrays["anchor_offsets"][[start, start + len(batch)]]
                active = {}
                for site, (anchor_rows, ids, offsets, _) in support.items():
                    lo, hi = offsets[[alo, ahi]]
                    active[site] = (anchor_rows[lo:hi] - alo, ids[lo:hi])
                candidates = [i for i in range(len(batch)) if (document_index + start + i) % 8 == 0]
                diagnostic_row = candidates[0] if calibrate and candidates else None
                values, scores, confidence, diagnostic = measure_batch(
                    backend, model, batch, active, calibrate_row=diagnostic_row)
                for i, (score, conf) in enumerate(zip(scores, confidence, strict=True)):
                    row = metadata[start + i]
                    row["confidence"][model] = conf
                    row["objective"][model] = score
                    if native_baseline:
                        drift = score - native_baseline[start+i]
                        row.setdefault("native_bf16_objective", {})[model] = native_baseline[start+i]
                        numerical_drift[model].append(abs(drift))
                    coverage[model]["native_tokens"] += row["models"][model]["last_context"] + 1
                    coverage[model]["measured_tokens"] += len(row["alignment"]["anchors"])
                for key, (e, a, stats) in values.items():
                    own[key][0].append(e)
                    own[key][1].append(a)
                    totals[key] += stats
                if diagnostic:
                    order = (document_index + start) // 8
                    eligible = sorted(diagnostic, key=lambda x: (x[1].matrix.matrix, x[1].matrix.layer, x[-1]))
                    types = sorted({d[1].matrix.matrix for d in eligible})
                    selected_type = types[order % len(types)]
                    quantile = (0.25, 0.6, 0.95)[(order // len(types)) % 3]
                    choices = [d for d in eligible if d[1].matrix.matrix == selected_type and d[-1] == quantile]
                    selection = choices[(order // len(types)) % len(choices)]
                    ablations.append(ablate(backend, model, batch[diagnostic_row], selection, settings["canary"]["slope_epsilon"]))
            if widened:
                native.bfloat16()
            for key, values in own.items():
                arrays[key + "__e"], arrays[key + "__a"] = [np.concatenate(group) for group in values]
        record_path = f"shard-{shard:04d}.json"
        measurement_path = f"shard-{shard:04d}.npz"
        write_json(args.output / record_path, metadata)
        np.savez_compressed(args.output / measurement_path, **arrays)
        files.extend([record_path, measurement_path])
        shard_index.append({"records": record_path, "measured": measurement_path, "background": bg_file,
                            "background_sha256": bg["artifacts"][bg_file], "anchors": task.anchor_count,
                            "samples": len(examples), "seconds": time.monotonic()-t0})
        document_index += len(examples)
        actual = sum((args.output / name).stat().st_size for name in files)
        if actual > args.output_budget_bytes:
            raise RuntimeError("measured storage budget exhausted")
        print(f"{args.split}: {document_index}/{len(rows)} samples, shard {shard} in {time.monotonic()-t0:.1f}s", flush=True)
    quality = {}
    for key, (error, energy, total, count) in totals.items():
        quality[key] = {"prediction_error_energy": error, "native_energy": energy,
                        "relative_output_mse": error / energy if energy > 0 else None,
                        "centered_output_fvu": error / (energy - total**2 / count) if energy > total**2 / count else None,
                        "scalar_output_count": int(count)}
    report = audit_ablations(ablations, settings["canary"]) if calibrate else None
    expected_ablations = settings["canary_ablations_per_model"]
    qualified = calibrate and all(
        report[m]["count"] == expected_ablations and report[m]["qualified"]
        and coverage[m]["measured_tokens"] >= settings["canary"]["min_native_context_coverage"] * coverage[m]["native_tokens"]
        for m in MODEL_ORDER
    )
    write_json(args.output / "ablations.json", ablations)
    write_json(args.output / "summary.json", {
        "split": args.split, "samples": len(rows), "anchors": anchor_count,
        "coverage": coverage, "matrix_output_reconstruction": quality, "numerical_validation": report,
        "canary_qualified": qualified, "projection_precision": settings.get("projection_precision", "native-bfloat16"),
        "native_widened_objective_abs_diff": {m: {"median": float(np.median(d)), "max": max(d)}
                                               for m, d in numerical_drift.items() if d},
        "wall_seconds": time.monotonic() - started,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "shards": shard_index, "raw_measurement_bytes": actual,
    })
    files.extend(["summary.json", "ablations.json"])
    seal(args.output, {
        "experiment": settings["experiment_id"], "split": args.split,
        "prepared_sha256": prepared_sha, "canary_sha256": canary_hash, "background_sha256": background_sha,
        "reuse_support_sha256": support_source, "part_index": args.part_index, "parts": args.parts,
        "full_split_samples": full_samples,
        "checkpoint_sha256": reference["checkpoint_manifest_sha256"], "config_sha256": sha(args.config),
        "importance_manifest_sha256": sha(importance_root / "manifest.json"),
        "source_revision": backend.provenance(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "measurement_source_hashes": {name: sha(Path(name)) for name in (
            "aspd/multimodel/cli/profile_open_ended.py", "aspd/multimodel/discovery/open_ended_measure.py"
        )},
        "document_ids": [r["document"]["id"] for r in rows],
    }, files)
    print(f"{args.split}: canary_qualified={qualified}, raw_bytes={actual}", flush=True)
    backend.close()


if __name__ == "__main__":
    main()
