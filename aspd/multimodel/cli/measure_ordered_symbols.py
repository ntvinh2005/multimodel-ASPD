"""Measure native assigned-order competence and local 4089 effects in C2 discovery."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, read, sealed, verified
from aspd.multimodel.cli.cache_interval_background import read_cached
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.measure_endpoint_binding import LOCAL, component
from aspd.multimodel.cli.measure_relational_composition import (
    ROLE,
    RelationalPool,
    bout,
    key,
)
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3 import ordered_symbols as design
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified


@torch.inference_mode()
def behavior(model, rows, device):
    values = []
    for row in rows:
        example = row["example"]
        expected = example["expected"]
        if expected is None:
            continue
        native = row["_native"]
        ids = torch.tensor([native["input_ids"]], device=device)
        result = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        labels = native["candidate_token_ids"]
        if native["prediction_token_index"] != ids.shape[1] - 1:
            raise ValueError("Behavior scoring must occur at the sealed final anchor")
        logp = result.log_softmax(dim=-1)
        scores = {k: float(logp[token]) for k, token in labels.items()}
        best = [k for k in scores if scores[k] == max(scores.values())]
        predicted = best[0] if len(best) == 1 else None
        correct_rank = int(example["options"][expected])
        chosen = int(example["options"][predicted]) if predicted is not None else 0
        values.append(
            {
                "example": key(row),
                "family": example["metadata"]["family_index"],
                "condition": example["metadata"]["condition"],
                "rank_delta": correct_rank,
                "options": example["options"],
                "expected": expected,
                "predicted": predicted,
                "scores": scores,
                "candidate_token_ids": labels,
                "prediction_position": native["prediction_token_index"],
                "prediction_anchor": row["final_anchor_id"],
                "exact": float(predicted == expected) if predicted is not None else 0.25,
                "direction": float(chosen * correct_rank > 0) if predicted is not None else 0.5,
                "reverse_margin": scores[expected]
                - next(scores[k] for k, v in example["options"].items() if int(v) == -correct_rank),
            }
        )
    return values


@torch.no_grad()
def alternative_reads(pool, model, task):
    """Record native reads of the union of active alternatives on assigned rows only."""
    rows = [r for r in pool.rows if r["example"]["metadata"]["domain"] == "assigned"]
    if not rows:
        return []
    c = component(model, LOCAL[model], "mlp_down")
    spec = pool.specs[model][c.matrix]
    supports = torch.stack(
        [
            pool.binary[c.gate.site][pool.indices[r["endpoints"][model][ROLE]["anchor"]]]
            for r in rows
        ]
    )
    indices = supports.any(dim=0).nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return []
    packed = pool.backend._model_inputs(task)[model]
    task_indices = {anchor: i for i, anchor in enumerate(task.anchor_ids)}
    batch = packed.subset([task_indices[r["endpoints"][model][ROLE]["anchor"]] for r in rows])
    x = capture_matrix_io(pool.backend.source_model(model), batch.to(pool.backend.device), [spec])[
        c.matrix
    ][0]
    write, read_factor = pool.backend.factors(model)[c.matrix]
    factors = indices.to(write.device)
    # Fp64 projections match the isolated C replay's read precision.
    projection = (x.double() @ read_factor[factors].to(x.device).double().T).cpu()
    scale = (write[factors].double().norm(dim=1) / pool.importance[c.matrix].sigma).cpu()
    mask = supports[:, indices.to(supports.device)].cpu()
    alternatives = []
    ids = [component(model, LOCAL[model], "mlp_down", int(g)).key for g in indices]
    for i, row in enumerate(rows):
        alternatives.append(
            {
                "example": key(row),
                "family": row["example"]["metadata"]["family_index"],
                "condition": row["example"]["metadata"]["condition"],
                "site": row["endpoints"][model][ROLE],
                "components": ids,
                "scale": scale.tolist(),
                "active": mask[i].tolist(),
                "ungated_projection": projection[i].tolist(),
                "signed_normalized": (projection[i] * scale * mask[i]).tolist(),
            }
        )
    return alternatives


def collect(pool, rows, model, task):
    ids, activation, profiles, boundaries = pool.profile(model, task)
    by_key = {
        (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r for r in rows
    }
    pairs = [("assigned", *p) for p in design.CONTEXT_PAIRS]
    pairs.extend((domain, *p) for domain in design.NATURAL for p in design.NATURAL_PAIRS)
    eager, interventions = {}, []
    for domain, reference, donor, label in pairs:
        if (domain, reference) not in by_key or (domain, donor) not in by_key:
            continue
        source, target = (by_key[domain, name] for name in (reference, donor))
        if (domain, reference) not in eager:
            eager[domain, reference] = pool.local(model, source)[0]
        interventions.append(
            {
                "model": model,
                "family": source["example"]["metadata"]["family_index"],
                "domain": domain,
                "contrast": label,
                "recipient_condition": reference,
                "donor_condition": donor,
                **bout(
                    source,
                    target,
                    pool,
                    ids,
                    activation,
                    boundaries,
                    eager[domain, reference],
                ),
            }
        )
    native_behavior = behavior(
        pool.backend.source_model(model),
        [dict(row, _native=row["models"][model]) for row in rows],
        pool.backend.device,
    )
    return {
        "profiles": profiles,
        "interventions": interventions,
        "behavior": native_behavior,
        "alternative_down_reads": alternative_reads(pool, model, task),
    }


def preparation_rows(root, manifest):
    with verified(root, manifest, "discovery.jsonl").open() as stream:
        return {key(row): row for row in map(json.loads, stream)}


def is_pool_unchanged(group, known, prior_group, prior_rows):
    """Transfer only identical complete joint encoder inputs in original order."""
    return group == prior_group and all(known[k] == prior_rows[k] for k in group["examples"])


def main_run(args):
    if os.environ.get("EXPERIMENT_C2_GPU_AUTHORIZED") != "1" or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Central Slurm GPU admission is required")
    config, reference = read_contract(args.config)
    prep, cache = sealed(args.prepared, "PREPARED"), sealed(args.background, "COMPLETE")
    if (
        config["experiment_id"] != design.DATASET
        or prep["dataset"] != design.DATASET
        or prep["configSha256"] != sha256_file(args.config)
        or prep["generatorSha256"] != sha256_file(Path(design.__file__))
        or cache["stage"] != "background-pools"
        or prep["backgroundSha256"] != sha256_file(args.background / "manifest.json")
    ):
        raise ValueError("C2 sealed inputs changed")
    known = preparation_rows(args.prepared, prep)
    groups = read(verified(args.prepared, prep, "pools.json"))
    requested = [group for group in groups if group["family"] < args.families]
    previous = sealed(args.reuse, "COMPLETE") if args.reuse else None
    prep_sha = sha256_file(args.prepared / "manifest.json")
    unchanged = set()
    if previous:
        if (
            previous["split"] != "discovery"
            or previous["dataset"] != design.DATASET
            or previous["backgroundSha256"] != prep["backgroundSha256"]
        ):
            raise ValueError("Pilot uses a different discovery contract")
        if previous["preparationSha256"] == prep_sha:
            unchanged = set(previous["pools"])
        else:
            if args.reuse_prepared is None:
                raise ValueError("Cross-preparation reuse requires the original sealed preparation")
            old_prep = sealed(args.reuse_prepared, "PREPARED")
            if (
                sha256_file(args.reuse_prepared / "manifest.json") != previous["preparationSha256"]
                or old_prep["backgroundSha256"] != prep["backgroundSha256"]
            ):
                raise ValueError("Original pilot preparation or natural background changed")
            prior_rows = preparation_rows(args.reuse_prepared, old_prep)
            prior_groups = {
                g["background"]: g
                for g in read(verified(args.reuse_prepared, old_prep, "pools.json"))
            }
            unchanged = {
                group["background"]
                for group in requested
                if group["background"] in previous["pools"]
                and is_pool_unchanged(group, known, prior_groups[group["background"]], prior_rows)
            }
    args.output.mkdir()
    start = time.monotonic()
    measured, timings, names = [], {}, []
    backend = V31CheckpointBackend(backend_options(reference), work_dir=args.output / "backend")
    try:
        importance, _ = _load_references(Path(reference["components"]["reference_posthoc_root"]))
        for j, group in enumerate(requested):
            start_group = time.monotonic()
            index = group["background"]
            group_names = [f"pool-{index}-{m}.json" for m in LOCAL]
            if index in unchanged:
                for name in group_names:
                    shutil.copyfile(verified(args.reuse, previous, name), args.output / name)
            else:
                rows = [known[k] for k in group["examples"]]
                task = task_pool_from_verified(rows, mechanism=design.DATASET)
                natural = read_cached(args.background, cache, index)
                pool = RelationalPool(
                    backend,
                    rows,
                    merge_task_and_background(task, natural, pool_anchors=2048),
                    importance,
                )
                for site, binary in pool.binary.items():
                    if int(binary.sum()) != 2048 * 32 or not torch.equal(
                        binary, pool.continuous[site] > 0
                    ):
                        raise ValueError("Joint natural BatchTopK invariant failed")
                for model, name in zip(LOCAL, group_names, strict=True):
                    write_json(args.output / name, collect(pool, rows, model, task))
                timings[str(index)] = time.monotonic() - start_group
            names.extend(group_names)
            measured.append(index)
            print(
                f"Completed C2 background {index}, family {group['family']}: "
                f"{time.monotonic() - start_group:.2f}s",
                flush=True,
            )
            if (
                timings
                and time.monotonic() - start + (len(requested) - j - 1) * max(timings.values())
                > args.max_seconds
            ):
                print("Remaining C2 groups exceed the runtime estimate", flush=True)
                break
        write_json(
            args.output / "manifest.json",
            {
                "dataset": design.DATASET,
                "split": "discovery",
                "checkpointSha256": CHECKPOINT,
                "preparationSha256": prep_sha,
                "backgroundSha256": sha256_file(args.background / "manifest.json"),
                "driverSha256": sha256_file(Path(__file__)),
                "pools": measured,
                "completeRequestedPools": len(measured) == len(requested),
                "requestedFamilies": args.families,
                "elapsedSeconds": time.monotonic() - start,
                "poolSeconds": timings,
                "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
                "reusePilotSha256": sha256_file(args.reuse / "manifest.json") if previous else None,
                "reusedInputIdenticalPools": sorted(unchanged.intersection(measured)),
                "backend": backend.provenance(),
                "runtime": runtime_provenance(),
                "artifacts": {n: sha256_file(args.output / n) for n in names},
            },
        )
        (args.output / "COMPLETE").write_text(sha256_file(args.output / "manifest.json") + "\n")
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prepared", "background", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--reuse-prepared", type=Path)
    parser.add_argument(
        "--families", choices=range(1, design.FAMILIES + 1), required=True, type=int
    )
    parser.add_argument("--max-seconds", default=630, type=float)
    main_run(parser.parse_args())


if __name__ == "__main__":
    main()
