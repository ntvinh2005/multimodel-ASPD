"""Measure discovery-only Gate/Up coefficient interchanges at the 4089 receiver."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, read, sealed, verified
from aspd.multimodel.cli.cache_interval_background import read_cached
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.measure_endpoint_binding import LOCAL, Pool, component
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.interval_isolation import MLPBoundary, activation_block
from aspd.multimodel.posthoc.relational_composition import (
    matched_direction,
    replay_branches,
    ungated_read,
)
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3 import relational_composition as design
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified

ROLE = "second_endpoint"
BRANCHES = ("gate", "up")
ARMS = ("gate_only", "up_only", "joint", "restore_gate", "restore_up")


def key(row):
    return row["example"]["example_id"]


def norm(vector):
    return float(vector.double().norm())


def readout(factor, vector):
    return float(ungated_read(factor, vector)) * factor.active


def seed_for(*values):
    return int.from_bytes(hashlib.sha256("/".join(values).encode()).digest()[:4], "big")


class RelationalPool(Pool):
    def profile(self, model, task):
        layer = LOCAL[model]
        ids = {
            label: component(model, layer, name)
            for label, name in (
                ("gate", "mlp_gate"),
                ("up", "mlp_up"),
                ("down", "mlp_down"),
                ("o", "o"),
            )
        }
        specs = [self.specs[model][c.matrix] for c in ids.values()]
        native_model = self.backend.source_model(model)
        paths = {s.matrix.matrix: s.module_path for s in specs}
        parent = native_model.get_submodule(paths["mlp_down"].rsplit(".", 1)[0])
        activation = activation_block(
            *(
                native_model.get_submodule(paths[name])
                for name in ("mlp_gate", "mlp_up", "mlp_down")
            ),
            parent,
        )
        packed = self.backend._model_inputs(task)[model]
        indices = {anchor: i for i, anchor in enumerate(task.anchor_ids)}
        profiles, boundaries = [], {}
        # Keep one entry per marked role and native token. Batch against the same
        # aligned input used to collect natural supports, then audit eager drift.
        sites = [(row, role) for row in self.rows for role in row["endpoints"][model]]
        for start in range(0, len(sites), 48):
            subset = sites[start : start + 48]
            packed_subset = packed.subset(
                [indices[row["endpoints"][model][role]["anchor"]] for row, role in subset]
            )
            saved = capture_matrix_io(native_model, packed_subset.to(self.backend.device), specs)
            for i, (row, role) in enumerate(subset):
                endpoint = row["endpoints"][model][role]
                index = self.indices[endpoint["anchor"]]
                terms = {}
                for label, c in ids.items():
                    factor = self.factor(c, row, role)
                    projection = float(ungated_read(factor, saved[c.matrix][0][i]))
                    scale = self.scale(c, factor)
                    coefficient = projection * factor.active
                    terms[label] = {
                        "component": c.key,
                        "bank": c.gate.site,
                        "active": factor.active,
                        "gate": float(self.continuous[c.gate.site][index, c.feature]),
                        "ungated_projection": projection,
                        "e": coefficient,
                        "scale": scale,
                        "write_norm": norm(factor.write),
                        "normalized": abs(coefficient) * scale,
                        "signed_normalized": coefficient * scale,
                    }
                profiles.append(
                    {
                        "example": key(row),
                        "family": row["example"]["group_id"],
                        **row["example"]["metadata"],
                        **endpoint,
                        "role": role,
                        "terms": terms,
                    }
                )
                if role == ROLE:
                    gate, up, down = (saved[ids[label].matrix] for label in (*BRANCHES, "down"))
                    if not torch.equal(gate[0][i], up[0][i]):
                        raise ValueError("Gate and Up do not have the same native input")
                    boundary = MLPBoundary(gate[0][i], gate[1][i], up[1][i], down[0][i], down[1][i])
                    boundary.require_parity(activation)
                    boundaries[key(row)] = boundary
        return ids, activation, profiles, boundaries

    def matched_learned(self, c, recipient, donor, clean, other, target):
        def support(row):
            index = self.indices[row["endpoints"][c.model][ROLE]["anchor"]]
            return self.binary[c.gate.site][index]

        available = (support(recipient) & support(donor)).nonzero(as_tuple=True)[0].tolist()
        matched = []
        requested = norm(target)
        candidate = self.factor(c, recipient, ROLE)
        baseline = abs(readout(candidate, clean.native_input)) * norm(candidate.write)
        if not requested or not baseline:
            return None
        for index in available:
            if index == c.feature:
                continue
            other_id = component(c.model, c.matrix.layer, c.matrix.matrix, index)
            factor = self.factor(other_id, recipient, ROLE)
            reference = readout(factor, clean.native_input)
            movement = readout(factor, other.native_input) - reference
            write_length = norm(factor.write)
            magnitude, amplitude = abs(movement) * write_length, abs(reference) * write_length
            if magnitude > 0 and amplitude > 0:
                gain = requested / magnitude
                # Keep the donor control active and its unscaled edit in the
                # candidate's order of magnitude before equalizing write norm.
                if 0.25 <= gain <= 4:
                    score = abs(math.log(gain)) + abs(math.log(amplitude / baseline))
                    matched.append(
                        (
                            score,
                            other_id.key,
                            factor.write.double() * (movement * gain),
                            gain,
                            amplitude,
                        )
                    )
        if not matched:
            return None
        _, identity, delta, gain, amplitude = min(matched, key=lambda item: (item[0], item[1]))
        return delta, {"component": identity, "gain": gain, "clean_write_norm": amplitude}


def bout(recipient, donor, pool, ids, activation, boundaries, eager, cross_donors=None):
    clean, other = (boundaries[key(row)] for row in (recipient, donor))
    factors = {label: pool.factor(c, recipient, ROLE) for label, c in ids.items()}
    donor_factors = {label: pool.factor(c, donor, ROLE) for label, c in ids.items()}
    down = factors["down"]
    scale = pool.scale(ids["down"], down)
    clean_e, donor_e = readout(down, clean.hidden), readout(donor_factors["down"], other.hidden)
    noise = {
        label: abs(
            readout(factors[label], clean.native_input)
            - readout(factors[label], eager.native_input)
        )
        for label in BRANCHES
    }
    down_floor = abs(clean_e - readout(down, eager.hidden))
    zero = {
        label: torch.zeros_like(factors[label].write, dtype=torch.float64) for label in BRANCHES
    }
    edits, removals, sources = {}, {}, {}
    for label in BRANCHES:
        factor = factors[label]
        keep = readout(factor, clean.native_input)
        replace = readout(donor_factors[label], other.native_input)
        supported = factor.active and donor_factors[label].active
        edits[label] = (replace - keep) * factor.write.double() if supported else zero[label]
        removals[label] = -keep * factor.write.double()
        sources[label] = {
            "component": ids[label].key,
            "bank": ids[label].gate.site,
            "clean_e": keep,
            "donor_e": replace,
            "clean_active": factor.active,
            "donor_active": donor_factors[label].active,
            "eager_batch_disagreement": noise[label],
            "nominal_patch_norm": norm(edits[label]),
        }
    if (
        replay_branches(clean, activation, down, **{f"{b}_delta": zero[b] for b in BRANCHES}).delta
        != 0
    ):
        raise ValueError("Zero-strength replay changed the receiver")
    resolutions = {
        "gate_only": ("gate",),
        "up_only": ("up",),
        "joint": BRANCHES,
        "restore_gate": ("up",),
        "restore_up": ("gate",),
    }
    arms = {}

    def run_arm(label, writes):
        result = replay_branches(clean, activation, down, writes["gate"], writes["up"])
        arms[label] = {
            **asdict(result),
            "w": abs(result.delta) * scale,
            "signed_w": result.delta * scale,
            "over_eager_disagreement": abs(result.delta) > down_floor,
        }

    for prefix, vectors in (("patch", edits), ("remove", removals)):
        for arm in ARMS:
            changed = resolutions[arm]
            if prefix == "patch" and not all(
                sources[b]["clean_active"] and sources[b]["donor_active"] for b in changed
            ):
                continue
            run_arm(
                f"{prefix}_{arm}", {b: vectors[b] if b in changed else zero[b] for b in BRANCHES}
            )
    controls = {"norm": {}, "active": {}}
    for branch in BRANCHES:
        if f"patch_{branch}_only" not in arms:
            continue
        seed = seed_for(key(recipient), key(donor), ids[branch].key)
        controls["norm"][branch] = matched_direction(edits[branch], seed=seed)
        run_arm(f"norm_control_{branch}", zero | {branch: controls["norm"][branch]})
        matched = pool.matched_learned(ids[branch], recipient, donor, clean, other, edits[branch])
        if matched is not None:
            delta, info = matched
            controls["active"][branch] = delta
            label = f"active_control_{branch}"
            run_arm(label, zero | {branch: delta})
            arms[label]["control"] = info
    for suffix, writes in controls.items():
        if "patch_joint" in arms and len(writes) == len(BRANCHES):
            run_arm(f"{suffix}_control_joint", writes)
    hybrid_sources = {}
    for label, donors in (cross_donors or {}).items():
        writes, provenance = {}, {}
        for branch, site in zip(BRANCHES, donors, strict=True):
            source = pool.factor(ids[branch], site, ROLE)
            if not source.active or not factors[branch].active:
                break
            target = readout(source, boundaries[key(site)].native_input)
            writes[branch] = (target - sources[branch]["clean_e"]) * factors[branch].write.double()
            provenance[branch] = key(site)
        if len(writes) == len(BRANCHES):
            run_arm(label, writes)
            hybrid_sources[label] = provenance
    model = ids["down"].model
    return {
        "recipient": key(recipient),
        "donor": key(donor),
        "recipient_site": recipient["endpoints"][model][ROLE],
        "donor_site": donor["endpoints"][model][ROLE],
        "sources": sources,
        "hybrid_sources": hybrid_sources,
        "target": ids["down"].key,
        "bank": ids["down"].gate.site,
        "recipient_e": clean_e,
        "donor_e": donor_e,
        "target_clean_active": down.active,
        "target_donor_active": donor_factors["down"].active,
        "target_eager_disagreement": down_floor,
        "scale": scale,
        "zero_replay_delta": 0.0,
        "same_receiver_tokens": recipient["endpoints"][model][ROLE]["token_ids"]
        == donor["endpoints"][model][ROLE]["token_ids"],
        "arms": arms,
    }


def run(args):
    if os.environ.get("EXPERIMENT_C_RELATIONAL_GPU_AUTHORIZED") != "1" or not os.environ.get(
        "SLURM_JOB_ID"
    ):
        raise ValueError("Central Slurm GPU admission is required")
    config, reference = read_contract(args.config)
    prep, cache = sealed(args.prepared, "PREPARED"), sealed(args.background, "COMPLETE")
    if (config["experiment_id"], prep["dataset"], prep["checkpointSha256"]) != (
        design.DATASET,
        design.DATASET,
        CHECKPOINT,
    ):
        raise ValueError("Unexpected Experiment C checkpoint or discovery contract")
    if prep["configSha256"] != sha256_file(args.config) or prep["backgroundSha256"] != sha256_file(
        args.background / "manifest.json"
    ):
        raise ValueError("Configuration or background set changed")
    if prep["generatorSha256"] != sha256_file(Path(design.__file__)):
        raise ValueError("Prepared discovery uses a different prompt generator")
    groups = read(verified(args.prepared, prep, "pools.json"))
    if [g["background"] for g in groups] != list(design.DISCOVERY_POOLS):
        raise ValueError("Discovery pool coordinates changed")
    with verified(args.prepared, prep, "discovery.jsonl").open() as stream:
        known = {key(r): r for r in map(json.loads, stream)}
    args.output.mkdir()
    start = time.monotonic()
    backend = V31CheckpointBackend(backend_options(reference), work_dir=args.output / "backend")
    try:
        importance, _ = _load_references(Path(reference["components"]["reference_posthoc_root"]))
        names, measured, timing = [], [], []
        for i, g in enumerate(groups[: args.families]):
            family_start = time.monotonic()
            rows = [known[k] for k in g["examples"]]
            by_key = {
                (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r
                for r in rows
            }
            task = task_pool_from_verified(rows, mechanism=design.DATASET)
            natural = read_cached(args.background, cache, g["background"])
            pool = RelationalPool(
                backend,
                rows,
                merge_task_and_background(task, natural, pool_anchors=2048),
                importance,
            )
            output = []
            for model in LOCAL:
                ids, activation, profiles, boundaries = pool.profile(model, task)
                for domain in design.DESCRIPTIONS:
                    eag = {}
                    for recipient, donor in design.DONOR_PAIRS:
                        site, peer = by_key[domain, recipient], by_key[domain, donor]
                        if recipient not in eag:
                            eag[recipient] = pool.local(model, site)[0]
                        cross_donors = None
                        if donor == "unrelated_labels_second":
                            context = by_key[domain, "unrelated_labels"]
                            entity = by_key[domain, "second_changed"]
                            cross_donors = {
                                "patch_gate_context_up_entity": (context, entity),
                                "patch_gate_entity_up_context": (entity, context),
                            }
                        output.append(
                            {
                                "model": model,
                                "domain": domain,
                                "family": site["example"]["group_id"],
                                "recipient_condition": recipient,
                                "donor_condition": donor,
                                **bout(
                                    site,
                                    peer,
                                    pool,
                                    ids,
                                    activation,
                                    boundaries,
                                    eag[recipient],
                                    cross_donors,
                                ),
                            }
                        )
                name = f"family-{i:02d}-{model}-profiles.json"
                write_json(args.output / name, profiles)
                names.append(name)
            name = f"family-{i:02d}-interventions.json"
            write_json(args.output / name, output)
            names.append(name)
            measured.append(g["background"])
            elapsed = time.monotonic() - family_start
            timing.append(elapsed)
            print(f"Completed family {i + 1}/{args.families} in {elapsed:.2f}s", flush=True)
            if time.monotonic() - start + (args.families - i - 1) * max(timing) > args.max_seconds:
                print("Remaining families exceed the discovery runtime budget", flush=True)
                break
        write_json(
            args.output / "manifest.json",
            {
                "dataset": design.DATASET,
                "split": "discovery",
                "families": len(measured),
                "pools": measured,
                "requestedFamilies": args.families,
                "familySeconds": timing,
                "maxSeconds": args.max_seconds,
                "checkpointSha256": CHECKPOINT,
                "preparationSha256": sha256_file(args.prepared / "manifest.json"),
                "backgroundSha256": sha256_file(args.background / "manifest.json"),
                "elapsedSeconds": time.monotonic() - start,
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
    for flag in ("config", "prepared", "background", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--families", choices=range(1, 9), default=8, type=int)
    parser.add_argument("--max-seconds", default=610, type=float)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
