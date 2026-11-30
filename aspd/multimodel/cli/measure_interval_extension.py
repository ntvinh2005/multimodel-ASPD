"""Capture Experiment C representatives and reuse fixed gates for targeted Taylor graphs."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.audit_interval_archive import (
    CHECKPOINT,
    MODELS,
    SEED_EDGES,
    read,
    sealed,
    verified,
)
from aspd.multimodel.cli.collect_aspd_semantic_contributions import gated_coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options, jsonl
from aspd.multimodel.cli.evaluate_temporal import pool_positions
from aspd.multimodel.cli.measure_induction_query import _bundle_target, _measure
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.ids import ComponentId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import (
    merge_task_and_background,
    subset_pool,
    task_pool_from_verified,
)
from aspd.multimodel.v3.interval_extension import DATASET


def authorized():
    if os.environ.get("EXPERIMENT_C_GPU_AUTHORIZED") != "1" or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError(
            "A researcher-authorized Slurm job is required for live Experiment C measurements"
        )


def prepared_inputs(args):
    config, ref = read_contract(args.config)
    manifest = sealed(args.prepared, "PREPARED")
    if (manifest["dataset"], config["experiment_id"], ref["checkpoint_manifest_sha256"]) != (
        DATASET,
        DATASET,
        CHECKPOINT,
    ):
        raise ValueError("Experiment C configuration or checkpoint mismatch")
    if manifest["configSha256"] != sha256_file(args.config):
        raise ValueError("Preparation does not match the experiment configuration")
    if (config["graph"]["k_par"], config["graph"]["tau"]) != (10, 0):
        raise ValueError("Taylor parent selection differs from Phase 2")
    pools = read(verified(args.prepared, manifest, "pools.json"))
    rows = {
        r["example"]["example_id"]: r
        for r in jsonl(verified(args.prepared, manifest, f"{args.split}.jsonl"))
    }
    if set(rows) != {key for pool in pools[args.split] for key in pool}:
        raise ValueError("Prepared pool inventory mismatch")
    return config, ref, manifest, pools, rows


def measurement_inventory(backend, importance, representatives):
    components = sorted(
        {c for cs in representatives.values() for c in cs}
        | {ComponentId.from_key(key) for edge in SEED_EDGES.values() for key in edge}
    )
    by_matrix = defaultdict(list)
    for col, component in enumerate(components):
        by_matrix[component.matrix].append((col, component))
    scale = np.empty(len(components))
    norms = np.empty(len(components))
    forced = set(c for pair in SEED_EDGES.values() for c in pair)
    for matrix, entries in by_matrix.items():
        u = backend.factors(matrix.model)[matrix][0]
        cols = [col for col, _ in entries]
        scale[cols] = importance[matrix].sigma
        norms[cols] = u[[c.feature for _, c in entries]].float().norm(dim=1).cpu().numpy()
    if not np.isfinite(scale).all() or not np.isfinite(norms).all() or np.any(scale <= 0):
        raise ValueError("Reference output scales or write norms invalid")
    metadata = [
        {
            "id": c.key,
            "sigma": float(scale[i]),
            "writeNorm": float(norms[i]),
            "gate": c.gate.key,
            "model": c.model,
            "seed_diagnostic": c.key in forced,
        }
        for i, c in enumerate(components)
    ]
    return by_matrix, metadata


def sparse_coefficients(backend, task, positions, indices, encoded, by_matrix):
    packed = backend._model_inputs(task)
    binary = {site: encoded.pool.gates[site][indices] for site in ("pre", "mid")}
    mapped_rows, columns, coefficients = [], [], []
    for model in MODELS:
        inputs = packed[model].subset(indices)
        factors = backend.factors(model)
        all_specs = tuple(s for s in backend.hook_specs(model) if s.matrix in by_matrix)
        for start in range(0, len(positions), 128):
            stop = min(start + 128, len(positions))
            batch = inputs.subset(list(range(start, stop))).to(backend.device)
            block = {site: gate[start:stop].to(backend.device) for site, gate in binary.items()}
            active = {
                site: set(gate.any(0).nonzero(as_tuple=True)[0].tolist())
                for site, gate in block.items()
            }
            members = {
                s.matrix: [
                    (col, c.feature)
                    for col, c in by_matrix[s.matrix]
                    if c.feature in active[s.matrix.site]
                ]
                for s in all_specs
            }
            specs = [s for s in all_specs if members[s.matrix]]
            if not specs:
                continue
            native = capture_matrix_io(backend.source_model(model), batch, specs)
            for matrix, (x, _) in native.items():
                cols, features = zip(*members[matrix], strict=True)
                y = gated_coefficients(
                    x, factors[matrix][1][list(features)], block[matrix.site][:, features]
                )
                ri, ci = y.nonzero(as_tuple=True)
                mapped_rows.append((ri + start).cpu().numpy())
                columns.append(np.asarray(cols)[ci.cpu().numpy()])
                coefficients.append(y[ri, ci].cpu().numpy())
    return {
        "row": np.concatenate(mapped_rows).astype(np.int32)
        if mapped_rows
        else np.empty(0, dtype=np.int32),
        "column": np.concatenate(columns).astype(np.int32)
        if columns
        else np.empty(0, dtype=np.int32),
        "e": np.concatenate(coefficients).astype(np.float32)
        if coefficients
        else np.empty(0, dtype=np.float32),
    }


def verify_freeze(path, prepared, config):
    value = sealed(path, "COMPLETE")
    if (
        value["dataset"] != DATASET
        or value["preparationSha256"] != sha256_file(prepared / "manifest.json")
        or value["configSha256"] != sha256_file(config)
    ):
        raise ValueError("Discovery freeze belongs to a different experiment")
    return read(verified(path, value, "freeze.json")), sha256_file(path / "manifest.json")


def measure(args):
    authorized()
    config, ref, _, pools, known = prepared_inputs(args)
    freeze_sha = None
    if args.split == "heldout":
        if args.freeze is None or args.max_pools is not None:
            raise ValueError("Full confirmation requires the sealed discovery freeze")
        _, freeze_sha = verify_freeze(args.freeze, args.prepared, args.config)
    cache = None
    if args.background_cache is not None:
        from aspd.multimodel.cli.cache_interval_background import read_cached, validated_cache

        cache = validated_cache(args, config, pools)
    args.output.mkdir()
    started = time.monotonic()
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream_state")
    posthoc = Path(ref["components"]["reference_posthoc_root"])
    importance, reps = _load_references(posthoc)
    try:
        by_matrix, cohort = measurement_inventory(backend, importance, reps)
        write_json(args.output / "cohort.json", cohort)
        names = ["cohort.json"]
        records = []
        skip = config["dataset"]["background_first_pool"] + (
            len(pools["discovery"]) if args.split == "heldout" else 0
        )
        selected = pools[args.split][: args.max_pools]
        background_pools = (
            backend.aligned_pools(len(selected), skip=skip)
            if cache is None
            else (read_cached(args.background_cache, cache, skip + n) for n in range(len(selected)))
        )
        for n, (group, background) in enumerate(zip(selected, background_pools, strict=True)):
            tick = time.monotonic()
            examples = [known[e] for e in group]
            task = task_pool_from_verified(examples, mechanism=DATASET)
            joined = merge_task_and_background(task, background, pool_anchors=2048)
            encoded = backend.encode_aligned_pool(joined, capture_preprojection=True)
            pool_id = f"{args.split}-{n:03d}"
            elements, flat = pool_positions(examples, encoded, pool_id)
            indices = [i for i, p in enumerate(flat) if p["roles"] and i < task.anchor_count]
            points = [flat[i] for i in indices]
            by_anchor = {p["anchor_id"]: i for i, p in enumerate(points)}
            metadata = []
            for e in elements:
                selected_positions = [p for p in e.pop("positions") if p["anchor_id"] in by_anchor]
                for p in selected_positions:
                    p["cache_row"] = by_anchor[p["anchor_id"]]
                metadata.append({**e, "positions": selected_positions})
            coefficients = sparse_coefficients(backend, task, points, indices, encoded, by_matrix)
            reference = encoded.preprojection_reference[indices].float().cpu().numpy()
            if reference.shape != (len(indices), 1024) or not np.isfinite(reference).all():
                raise ValueError("Pooled PRE/MID reference changed")
            data, arrays = f"{pool_id}.json.gz", f"{pool_id}.npz"
            (args.output / data).write_bytes(
                gzip.compress(json.dumps(metadata, allow_nan=False).encode(), mtime=0)
            )
            np.savez_compressed(
                args.output / arrays,
                **coefficients,
                reference=reference,
                anchors=np.asarray([p["anchor_id"] for p in points]),
            )
            names += [data, arrays]
            records.append(
                {
                    "id": pool_id,
                    "background_pool": skip + n,
                    "examples": group,
                    "anchors": len(indices),
                    "background_anchor_sha256": digest_anchors(
                        joined.anchor_ids[task.anchor_count :]
                    ),
                    "seconds": time.monotonic() - tick,
                }
            )
            if (
                sum((args.output / name).stat().st_size for name in names)
                > config["runtime"]["max_output_bytes_per_split"]
            ):
                raise ValueError("Experiment C coefficient cache exceeded its split budget")
            print(
                pool_id,
                "marked anchors",
                len(points),
                "nonzero coefficients",
                len(coefficients["e"]),
                flush=True,
            )
        finish(
            args,
            "profile",
            names,
            started,
            {
                "split": args.split,
                "completeSplit": len(selected) == len(pools[args.split]),
                "pools": records,
                "freezeSha256": freeze_sha,
                "backgroundCacheSha256": (
                    sha256_file(args.background_cache / "manifest.json")
                    if cache is not None
                    else None
                ),
                "backend": backend.provenance(),
                "representativesSha256": sha256_file(posthoc / "representatives/COMPLETE"),
                "importanceSha256": sha256_file(posthoc / "importance/COMPLETE"),
            },
        )
    finally:
        backend.close()


def digest_anchors(ids):
    import hashlib

    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def finish(args, stage, names, start, metadata):
    write_json(
        args.output / "manifest.json",
        {
            "dataset": DATASET,
            "stage": stage,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(args.config),
            "preparationSha256": sha256_file(args.prepared / "manifest.json"),
            "sourceSha256": sha256_file(Path(__file__)),
            "runtime": runtime_provenance(),
            "elapsedSeconds": time.monotonic() - start,
            "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else None,
            **metadata,
            "artifacts": {name: sha256_file(args.output / name) for name in names},
        },
    )
    (args.output / "COMPLETE").write_text(sha256_file(args.output / "manifest.json") + "\n")


def checked_profiles(args, config_sha):
    manifest = sealed(args.profile, "COMPLETE")
    if (
        manifest["dataset"] != DATASET
        or manifest["stage"] != "profile"
        or manifest["split"] != args.split
        or not manifest["completeSplit"]
        or manifest["configSha256"] != config_sha
        or manifest["preparationSha256"] != sha256_file(args.prepared / "manifest.json")
    ):
        raise ValueError("Need this experiment's full matching profile cache")
    return manifest


def pool_metadata(root, manifest, pool):
    payload = json.loads(
        gzip.decompress(verified(root, manifest, pool["id"] + ".json.gz").read_bytes())
    )
    if [e["example_id"] for e in payload] != pool["examples"]:
        raise ValueError("Pool examples do not match the manifest")
    return payload


def verify_position(example, point, known):
    original = known[example["example_id"]]
    candidates = [
        a for a in original["alignment"]["anchors"] if a["anchor_id"] == point["anchor_id"]
    ]
    if (
        example["prompt"] != original["example"]["prompt"]
        or len(candidates) != 1
        or candidates[0]["positions"] != point["native"]
        or candidates[0]["character_boundary"] != point["character_boundary"]
        or candidates[0]["canonical_prefix_sha256"] != point["prefixSha256"]
    ):
        raise ValueError("Replayed graph/edge position does not match the verified prompt")


def graph(args):
    authorized()
    config, ref, _, _, known = prepared_inputs(args)
    profiles = checked_profiles(args, sha256_file(args.config))
    freeze, freeze_sha = verify_freeze(args.freeze, args.prepared, args.config)
    if args.split == "heldout" and profiles["freezeSha256"] != freeze_sha:
        raise ValueError("Confirmation used a different nomination")
    if args.split == "discovery" and freeze["discoveryManifestSha256"] != sha256_file(
        args.profile / "manifest.json"
    ):
        raise ValueError("Graph plan belongs to a different discovery profile")
    args.output.mkdir()
    start = time.monotonic()
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream_state")
    importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    files = []
    try:
        planned = {
            model: [ComponentId.from_key(key) for key in values]
            for model, values in freeze["graph_targets"].items()
        }
        candidates = []
        for pool in profiles["pools"]:
            for e in pool_metadata(args.profile, profiles, pool):
                group_index = int(e["group_id"].split("/")[-1])
                if group_index >= config["graph"]["groups_per_split"] or e["metadata"][
                    "condition"
                ] not in (
                    "reference",
                    "mentions",
                    "product_ids",
                    "between",
                    "reversed",
                ):
                    continue
                candidates.append(e)
        for n, e in enumerate(candidates):
            task = task_pool_from_verified([known[e["example_id"]]], mechanism=DATASET)
            graphs = {}
            for point in e["positions"]:
                verify_position(e, point, known)
                local = defaultdict(tuple)
                for model, targets in planned.items():
                    for component in targets:
                        g = component.gate
                        if g.feature in point[g.site]["active_gate_ids"]:
                            local[g, model] += (component,)
                if not local:
                    continue
                anchor = point["anchor_id"]
                frame = subset_pool(task, [task.anchor_ids.index(anchor)])
                obs = {
                    **point,
                    "model_positions": {m: p["token_index"] for m, p in point["native"].items()},
                }
                results, norms = _measure(
                    backend, frame, [obs], {anchor: {g for g, _ in local}}, local, importance
                )
                graphs[anchor] = {
                    "point": point,
                    "targets": {
                        m: [
                            _bundle_target(c, results[anchor][c], norms[c], importance)
                            for (g, model), cs in local.items()
                            if m == model
                            for c in cs
                        ]
                        for m in MODELS
                    },
                }
            name = f"graph-{n:04d}.json"
            write_json(
                args.output / name,
                {"example": e["example_id"], "condition": e["condition"], "graphs": graphs},
            )
            files.append(name)
        finish(
            args,
            "graph",
            files,
            start,
            {
                "split": args.split,
                "freezeSha256": freeze_sha,
                "profileSha256": sha256_file(args.profile / "manifest.json"),
            },
        )
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "graph"))
    for flag in ("config", "prepared", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    for flag in ("freeze", "profile"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--split", choices=("discovery", "heldout"), required=True)
    parser.add_argument("--max-pools", type=int, choices=(1,))
    parser.add_argument("--background-cache", type=Path)
    args = parser.parse_args()
    if args.stage == "graph" and (args.freeze is None or args.profile is None):
        parser.error("graph requires --profile and --freeze")
    (measure if args.stage == "profile" else graph)(args)


if __name__ == "__main__":
    main()
