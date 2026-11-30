"""Freeze, prepare, and measure Experiment C's independent confirmation."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, read, sealed, verified
from aspd.multimodel.cli.cache_interval_background import cache_name, read_cached
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.measure_endpoint_binding import LOCAL
from aspd.multimodel.cli.measure_relational_composition import (
    BRANCHES,
    ROLE,
    RelationalPool,
    bout,
    key,
    norm,
    readout,
)
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.prepare_endpoint_binding import native_endpoints
from aspd.multimodel.cli.prepare_interval_extension import write_rows
from aspd.multimodel.cli.prepare_temporal import prepare_example
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.ids import ComponentId
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3 import relational_confirmation as design
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified


def strict_config(path):
    config, reference = read_contract(path)
    if (
        config["experiment_id"] != design.DATASET
        or config["dataset"]["confirmation_families"] != len(design.POOLS)
        or reference["checkpoint_manifest_sha256"] != CHECKPOINT
    ):
        raise ValueError("Unexpected Experiment C confirmation contract")
    return config, reference


def case_rows(run, manifest):
    for name in sorted(manifest["artifacts"]):
        if name.endswith("-interventions.json"):
            yield from read(verified(run, manifest, name))


def freeze(args):
    strict_config(args.config)
    discovery = sealed(args.discovery, "COMPLETE")
    prepared = sealed(args.discovery_preparation, "PREPARED")
    if (
        discovery["families"] != len(design.POOLS)
        or discovery["split"] != "discovery"
        or discovery["checkpointSha256"] != CHECKPOINT
        or discovery["preparationSha256"]
        != sha256_file(args.discovery_preparation / "manifest.json")
    ):
        raise ValueError("Freeze requires the complete, matching expanded-domain discovery")
    counts = {}
    for row in case_rows(args.discovery, discovery):
        if row["domain"] not in design.DOMAINS:
            continue
        for branch in BRANCHES:
            arm = row["arms"].get(f"active_control_{branch}")
            if arm:
                scope = f"{row['model']}/{row['domain']}/{branch}"
                counts.setdefault(scope, Counter())[arm["control"]["component"]] += 1
    controls = {
        scope: [
            identity
            for identity, _ in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        ]
        for scope, counter in sorted(counts.items())
    }
    args.output.mkdir(parents=True)
    write_json(
        args.output / "plan.json",
        {
            "dataset": design.DATASET,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(args.config),
            "generatorSha256": sha256_file(Path(design.__file__)),
            "driverSha256": sha256_file(Path(__file__)),
            "scorerSha256": sha256_file(
                Path(__file__).with_name("score_relational_confirmation.py")
            ),
            "discoverySha256": sha256_file(args.discovery / "manifest.json"),
            "discoveryPreparationSha256": sha256_file(args.discovery_preparation / "manifest.json"),
            "backgroundSha256": prepared["backgroundSha256"],
            "pools": list(design.POOLS),
            "primary_hypotheses": {
                "frame_wording": {
                    "models": list(LOCAL),
                    "domains": ["price", "product", "weekday"],
                    "contrast": ["reference", "frame_change"],
                    "arm": "patch_joint",
                    "expected_sign": "The donor-directed gap closure is positive; paired closure exceeds both controls",
                },
                "preceding_entity": {
                    "models": ["gemma"],
                    "domains": ["temporal", "product"],
                    "contrast": ["reference", "first_changed"],
                    "arm": "patch_joint",
                    "expected_sign": "The donor-directed gap closure is positive; paired closure exceeds both controls",
                },
            },
            "secondary": [
                "temporal frame wording",
                "marker-only change",
                "same-frame paraphrase",
                "role cue only",
                "price first-value donor",
                "other models first-value donor",
            ],
            "eligibility": {
                "support": "both native candidate sites active and receiver native token IDs/positions identical",
                "resolution": "each branch edit survives native cast; absolute Down effect strictly exceeds eager vs batched discrepancy",
                "control_gain_interval": [0.25, 4.0],
                "controls": "first jointly active fixed learned ID with gain in interval; orthogonal same nominal norm control",
                "minimum_eligible_families": 6,
                "minimum_fraction_directional_and_resolved": 0.75,
                "minimum_joint_control_pairs_each": 6,
                "interval": "95% independent family bootstrap; paired closure lower bound strictly positive for both controls",
            },
            "learned_controls": controls,
        },
    )
    (args.output / "FROZEN").write_text(sha256_file(args.output / "plan.json") + "\n")


def load_plan(path, config):
    plan = read(path / "plan.json")
    if (path / "FROZEN").read_text().strip() != sha256_file(path / "plan.json"):
        raise ValueError("The Experiment C confirmation plan seal does not match")
    if (
        plan["dataset"] != design.DATASET
        or plan["checkpointSha256"] != CHECKPOINT
        or plan["configSha256"] != sha256_file(config)
        or plan["generatorSha256"] != sha256_file(Path(design.__file__))
        or plan["driverSha256"] != sha256_file(Path(__file__))
    ):
        raise ValueError("Confirmation execution differs from the frozen plan")
    return plan


def prepare(args):
    config, reference = strict_config(args.config)
    plan = load_plan(args.freeze, args.config)
    previous = sealed(args.discovery_preparation, "PREPARED")
    cache = sealed(args.background, "COMPLETE")
    if plan["backgroundSha256"] != sha256_file(args.background / "manifest.json") or plan[
        "discoveryPreparationSha256"
    ] != sha256_file(args.discovery_preparation / "manifest.json"):
        raise ValueError("Confirmation inputs differ from the frozen plan")
    with verified(args.discovery_preparation, previous, "discovery.jsonl").open() as stream:
        seen = {r["example"]["prompt"] for r in map(json.loads, stream)}
    registry, tokenizers = load_tokenizer_contract(reference)
    cap = config["dataset"]["max_sequence_tokens"]
    rows, inventory, audit = [], [], Counter()
    for pool, examples in design.examples(config["seed"]):
        verified(args.background, cache, cache_name(pool))
        group = {}
        for example in examples:
            if example["prompt"] in seen:
                raise ValueError(f"Duplicate prompt {example['example_id']}")
            seen.add(example["prompt"])
            row = prepare_example(example, tokenizers, cap, design.DATASET)
            if row["unavailable_spans"]:
                raise ValueError(f"Unaligned marked span: {example['example_id']}")
            row["endpoints"] = native_endpoints(row, tokenizers, cap)
            group[example["metadata"]["domain"], example["metadata"]["condition"]] = row
        for domain in design.DOMAINS:
            for recipient, donor in design.PAIRS:
                for model in LOCAL:
                    clean, other = (
                        group[domain, label]["endpoints"][model][ROLE]
                        for label in (recipient, donor)
                    )
                    label = f"{model}/{domain}/{recipient}/{donor}"
                    audit[label + "/n"] += 1
                    audit[label + "/same_receiver_tokens"] += (
                        clean["token_ids"] == other["token_ids"]
                    )
                    audit[label + "/same_receiver_position"] += (
                        clean["position"] == other["position"]
                    )
        task_anchors = sum(len(r["alignment"]["anchors"]) for r in group.values())
        if task_anchors > reference["batch_topk"]["task_anchor_budget_per_pool"]:
            raise ValueError("The family exceeds the fixed joint pool contract")
        inventory.append(
            {
                "background": pool,
                "examples": [key(r) for r in group.values()],
                "task_anchors": task_anchors,
            }
        )
        rows.extend(group.values())
    args.output.mkdir(parents=True)
    write_rows(args.output / "confirmation.jsonl", rows)
    write_json(args.output / "pools.json", inventory)
    write_json(args.output / "tokenization-audit.json", dict(audit))
    write_json(
        args.output / "manifest.json",
        {
            "dataset": design.DATASET,
            "checkpointSha256": CHECKPOINT,
            "configSha256": sha256_file(args.config),
            "planSha256": sha256_file(args.freeze / "plan.json"),
            "backgroundSha256": plan["backgroundSha256"],
            "models": {
                name: {"revision": spec.revision, "tokenizer_revision": spec.tokenizer_revision}
                for name, spec in registry.items()
            },
            "artifacts": {
                name: sha256_file(args.output / name)
                for name in ("confirmation.jsonl", "pools.json", "tokenization-audit.json")
            },
            "runtime": runtime_provenance(),
        },
    )
    (args.output / "PREPARED").write_text(sha256_file(args.output / "manifest.json") + "\n")


class FrozenPool(RelationalPool):
    def matched_learned(self, c, recipient, donor, clean, other, target):
        domain = recipient["example"]["metadata"]["domain"]
        branch = c.matrix.matrix.removeprefix("mlp_")
        target_size = norm(target)
        if not target_size:
            return None
        for identity in self.learned_controls[f"{c.model}/{domain}/{branch}"]:
            frozen = ComponentId.from_key(identity)
            if frozen.matrix != c.matrix or frozen.feature == c.feature:
                raise ValueError("Invalid frozen control for this physical matrix")
            same = self.factor(frozen, recipient, ROLE)
            counterpart = self.factor(frozen, donor, ROLE)
            if not same.active or not counterpart.active:
                continue
            original_e = readout(same, clean.native_input)
            movement = readout(same, other.native_input) - original_e
            length = norm(same.write)
            if not movement or not original_e or not length:
                continue
            gain = target_size / (abs(movement) * length)
            if 0.25 <= gain <= 4:
                return (same.write.double() * (movement * gain)), {
                    "component": identity,
                    "gain": gain,
                    "clean_write_norm": abs(original_e) * length,
                    "frozen_candidacy": True,
                }
        return None


def run(args):
    if os.environ.get(
        "EXPERIMENT_C_RELATIONAL_CONFIRM_GPU_AUTHORIZED"
    ) != "1" or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Central Slurm GPU confirmation admission is required")
    _, reference = strict_config(args.config)
    plan = load_plan(args.freeze, args.config)
    prep, cache = sealed(args.prepared, "PREPARED"), sealed(args.background, "COMPLETE")
    if prep["planSha256"] != sha256_file(args.freeze / "plan.json") or prep[
        "backgroundSha256"
    ] != sha256_file(args.background / "manifest.json"):
        raise ValueError("Prepared confirmation differs from the frozen plan")
    groups = read(verified(args.prepared, prep, "pools.json"))
    if [g["background"] for g in groups] != plan["pools"]:
        raise ValueError("Frozen confirmation pool assignments changed")
    with verified(args.prepared, prep, "confirmation.jsonl").open() as stream:
        records = {key(r): r for r in map(json.loads, stream)}
    args.output.mkdir()
    start = time.monotonic()
    backend = V31CheckpointBackend(backend_options(reference), work_dir=args.output / "backend")
    try:
        importance, _ = _load_references(Path(reference["components"]["reference_posthoc_root"]))
        names, timing = [], []
        for i, group in enumerate(groups):
            family_start = time.monotonic()
            rows = [records[k] for k in group["examples"]]
            by_key = {
                (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r
                for r in rows
            }
            task = task_pool_from_verified(rows, mechanism=design.DATASET)
            natural = read_cached(args.background, cache, group["background"])
            pool = FrozenPool(
                backend,
                rows,
                merge_task_and_background(task, natural, pool_anchors=2048),
                importance,
            )
            pool.learned_controls = plan["learned_controls"]
            results = []
            for model in LOCAL:
                ids, activation, profiles, boundaries = pool.profile(model, task)
                for domain in design.DOMAINS:
                    eager = {}
                    for a, b in design.PAIRS:
                        recipient, donor = by_key[domain, a], by_key[domain, b]
                        if a not in eager:
                            eager[a] = pool.local(model, recipient)[0]
                        results.append(
                            {
                                "model": model,
                                "domain": domain,
                                "family": recipient["example"]["group_id"],
                                "recipient_condition": a,
                                "donor_condition": b,
                                **bout(
                                    recipient, donor, pool, ids, activation, boundaries, eager[a]
                                ),
                            }
                        )
                name = f"family-{i:02d}-{model}-profiles.json"
                write_json(args.output / name, profiles)
                names.append(name)
            name = f"family-{i:02d}-interventions.json"
            write_json(args.output / name, results)
            names.append(name)
            elapsed = time.monotonic() - family_start
            timing.append(elapsed)
            print(
                f"Completed frozen confirmation family {i + 1}/{len(groups)} in {elapsed:.2f}s",
                flush=True,
            )
        write_json(
            args.output / "manifest.json",
            {
                "dataset": design.DATASET,
                "split": "confirmation",
                "families": len(groups),
                "checkpointSha256": CHECKPOINT,
                "backgroundSha256": prep["backgroundSha256"],
                "planSha256": prep["planSha256"],
                "preparationSha256": sha256_file(args.prepared / "manifest.json"),
                "elapsedSeconds": time.monotonic() - start,
                "familySeconds": timing,
                "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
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
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase, flags in (
        (freeze, ("discovery", "discovery-preparation")),
        (prepare, ("freeze", "discovery-preparation", "background")),
        (run, ("freeze", "prepared", "background")),
    ):
        item = commands.add_parser(phase.__name__)
        for flag in ("config", "output", *flags):
            item.add_argument(f"--{flag}", type=Path, required=True)
        item.set_defaults(execute=phase)
    args = parser.parse_args()
    args.execute(args)


if __name__ == "__main__":
    main()
