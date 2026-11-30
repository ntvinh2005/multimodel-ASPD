"""Measure matched role probes and isolated rank-one modulation in Experiment A."""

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

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3 import temporal_context_roles as design
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    merge_task_and_background,
    task_pool_from_verified,
)
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.temporal_context_replay import Intervention, replay

CIRCUITS = {
    "gemma": ("gemma.L13.o/7419", "gemma.L15.mlp_gate/1117", "gemma.L15.mlp_down/7417",
              "gemma.L16.v/1529", "gemma.L14.mlp_gate/7417"),
    "smol": ("smol.L09.o/7419", "smol.L08.mlp_up/1117", "smol.L08.mlp_down/7417",
             "smol.L10.k/1529"),
    "granite": ("granite.L20.o/7419", "granite.L20.mlp_gate/1117", "granite.L20.mlp_down/7417",
                "granite.L22.v/1529"),
}
MEMBERS = {model: tuple(map(ComponentId.from_key, ids)) for model, ids in CIRCUITS.items()}
PRIMARY = ("plain", "paraphrase", "cue_conflict")


def archive_peers(reps, source):
    return sorted({c for cs in reps.values() for c in cs if c.matrix == source.matrix and c != source})


def point_rows(records, task):
    by_id = {anchor: index for index, anchor in enumerate(task.anchor_ids)}
    points = []
    for record in records:
        for name, point in record["marked"].items():
            if point is not None:
                points.append((record, name, point, by_id[point["anchor_id"]]))
    return points


def matrix_data(backend, task, indices, model, components):
    wanted = {c.matrix for c in components}
    base = backend._model_inputs(task)[model]
    observe = [s for s in backend.hook_specs(model) if s.matrix in wanted]
    captured = defaultdict(dict)
    for offset in range(0, len(task.document_ids), 16):
        chosen = [i for i in indices if offset <= int(base.anchor_document[i]) < offset + 16]
        if not chosen:
            continue
        inputs = base.subset(chosen).to(backend.device)
        for matrix, (x, _) in capture_matrix_io(backend.source_model(model), inputs, observe).items():
            captured[matrix].update(zip(chosen, x.float(), strict=True))
    return captured


def collect_pool(backend, task, encoded, points, peers, importance, pool_id):
    indices = sorted({index for _r, _n, _p, index in points})
    rows, controls = [], []
    for model in MODEL_ORDER:
        components = MEMBERS[model]
        source = components[0]
        matrices = matrix_data(backend, task, indices, model, components)
        factors = backend.factors(model)
        reads = {}
        scales = {}
        for c in components:
            u, v = factors[c.matrix]
            x = torch.stack([matrices[c.matrix][i] for i in indices])
            reads[c] = dict(zip(indices, (x @ v[c.feature].float()).tolist(), strict=True))
            scales[c] = float(u[c.feature].float().norm()) / importance[c.matrix].sigma
        # Archived representative peers are measured only at main-expression
        # end points. Controls are frozen from discovery before confirmation.
        control_positions = [
            (rec, idx) for rec, name, _point, idx in points
            if name == "complete" and rec["example"]["surface"] == "day_month"
            and rec["example"]["role"] in {"calendar", "warehouse"}
        ]
        features = [c.feature for c in peers[model]]
        if features and control_positions:
            x = torch.stack([matrices[source.matrix][idx] for _, idx in control_positions])
            u, v = factors[source.matrix]
            projection = x @ v[features].float().T
            scales_control = u[features].float().norm(dim=1) / importance[source.matrix].sigma
            support = encoded.pool.gates[source.gate.site][
                [idx for _, idx in control_positions]
            ][:, features]
            strength = (projection.abs() * scales_control).cpu().numpy()
            for k, (rec, idx) in enumerate(control_positions):
                controls.append({
                    "model": model, "group": rec["example"]["group"], "example": rec["example"]["id"],
                    "role": rec["example"]["role"], "wording": rec["example"]["wording"],
                    "active": support[k].cpu().tolist(),
                    "projections": projection[k].cpu().tolist(),
                    "strength": strength[k].tolist(),
                    "source_active": bool(encoded.pool.gates[source.gate.site][idx, source.feature]),
                    "source_strength": abs(reads[source][idx]) * scales[source],
                })
        for rec, name, point, idx in points:
            e = rec["example"]
            pos = point["positions"][model]["token_index"]
            for c in components:
                active = bool(encoded.pool.gates[c.gate.site][idx, c.feature])
                coefficient = reads[c][idx] if active else 0.0
                rows.append({
                    "group": e["group"], "example": e["id"], "role": e["role"], "surface": e["surface"],
                    "wording": e["wording"], "condition": e["condition"], "position": name, "model": model,
                    "anchor": point["anchor_id"], "token_index": pos,
                    "char_boundary": point["character_boundary"],
                    "prefix": e["prompt"][:point["character_boundary"]],
                    "native_token": rec["models"][model]["input_ids"][pos],
                    "component": c.key, "gate": c.gate.key, "pool": pool_id, "active": active,
                    "continuous_gate": float(encoded.continuous[c.gate.site][idx, c.feature]),
                    "projection": reads[c][idx], "coefficient": coefficient,
                    "signed_normalized": coefficient * scales[c], "normalized": abs(coefficient) * scales[c],
                })
    return rows, controls


def freeze_controls(peers, controls, min_groups=3):
    """Rank active same-matrix peers by family overlap and magnitude fidelity."""
    frozen = {}
    for model in MODEL_ORDER:
        cases = [r for r in controls if r["model"] == model and r["wording"] == "plain"]
        ranked = []
        for index, c in enumerate(peers[model]):
            joint = [r for r in cases if r["source_active"] and r["active"][index]]
            groups = len({r["group"] for r in joint})
            role_counts = {role: len({r["group"] for r in joint if r["role"] == role})
                           for role in ("calendar", "warehouse")}
            if min(role_counts.values()) < min_groups:
                continue
            scale_error = np.median([
                abs(np.log((r["strength"][index] + 1e-12) / (r["source_strength"] + 1e-12)))
                for r in joint
            ])
            support_error = np.mean([r["source_active"] != r["active"][index] for r in cases])
            ranked.append((float(support_error + scale_error), -groups, c.key, role_counts))
        frozen[model] = [
            {"component": c, "joint_groups": -g, "score": s, "role_groups": rg}
            for s, g, c, rg in sorted(ranked)[:2]
        ]
    return frozen


def effect_rows(backend, records, rows, peers, controls, frozen, importance, conditions, seed):
    measured = {(r["example"], r["component"]): r for r in rows if r["position"] == "complete"}
    by_group = defaultdict(dict)
    for record in records:
        e = record["example"]
        by_group[e["group"]][e["condition"]] = record
    control_case = {(r["model"], r["example"]): r for r in controls}
    out = []
    for model in MODEL_ORDER:
        source, first, down, terminal, *_ = MEMBERS[model]
        downstream = [c for c in (first, down, terminal) if source.matrix.is_upstream_of(c.matrix)]
        mediator = down if down in downstream and down.matrix.is_upstream_of(terminal.matrix) else None
        factors = backend.factors(model)
        native = backend.source_model(model)
        specs = backend.hook_specs(model)
        control_ids = [ComponentId.from_key(c["component"]) for c in frozen[model]]
        peer_index = {c: i for i, c in enumerate(peers[model])}
        for family, group in by_group.items():
            for condition in conditions:
                recipient = group[condition]
                rec = recipient["example"]
                ids = recipient["models"][model]["input_ids"]
                position = recipient["marked"]["complete"]["positions"][model]["token_index"]
                support = {c.gate: measured[rec["id"], c.key]["active"] for c in MEMBERS[model]}
                control = control_case[model, rec["id"]]
                for c in control_ids:
                    support[c.gate] = control["active"][peer_index[c]]
                opposite = "warehouse" if rec["role"] == "calendar" else "calendar"
                donor = group[f"{opposite}/{rec['wording']}/day_month"]["example"]["id"]
                same = group[f"{rec['role']}/paraphrase/day_month"]["example"]["id"]
                d = measured[donor, source.key]["coefficient"]
                s = measured[same, source.key]["coefficient"]
                donor_eligible = bool(support[source.gate] and measured[donor, source.key]["active"])
                same_eligible = bool(support[source.gate] and measured[same, source.key]["active"])
                opposite_strength = float(donor_eligible)
                same_strength = float(same_eligible)
                interventions = [
                    Intervention("no_op", source, 0.0),
                    Intervention("remove", source, 1.0),
                    Intervention("half_remove", source, 0.5),
                    Intervention("opposite_role", source, opposite_strength, donor=d),
                    Intervention("same_role_paraphrase", source, same_strength, donor=s),
                    Intervention("matched_norm", source, opposite_strength, donor=d, norm_control_seed=seed),
                ]
                if mediator:
                    interventions += [
                        Intervention("opposite_role_restore_down", source, opposite_strength, donor=d, restore=True),
                        Intervention("remove_restore_down", source, 1.0, restore=True),
                    ]
                interventions += [
                    Intervention(f"peer_remove_{index}", c, 1.0) for index, c in enumerate(control_ids)
                ]
                replayed = replay(native, specs, factors, ids, position, downstream, support,
                                  interventions, mediator=mediator)
                for trace, receiver in (("o_to_motif", downstream), ("local_1117_to_7417", [down]),
                                        ("local_7417_to_1529", [terminal])):
                    if trace != "o_to_motif":
                        driver = first if trace.startswith("local_1117") else down
                        local = [Intervention("no_op", driver, 0.0), Intervention("remove", driver, 1.0),
                                 Intervention("half_remove", driver, 0.5)]
                        replayed = replay(native, specs, factors, ids, position, receiver, support, local)
                        peer_info = []
                    else:
                        driver, peer_info = source, [c.key for c in control_ids]
                    arms = replayed["arms"]
                    for component in receiver:
                        c = replayed["receiver"][component.key]
                        clean = c["coefficient"][0]
                        factor = float(factors[component.matrix][0][component.feature].float().norm())
                        scale = importance[component.matrix].sigma
                        values = {k: float(v - clean) for k, v in zip(arms, c["coefficient"], strict=True)}
                        capture = measured[rec["id"], component.key]["coefficient"]
                        out.append({
                            "model": model, "group": family, "example": rec["id"], "role": rec["role"],
                            "wording": rec["wording"], "trace": trace, "source": driver.key,
                            "receiver": component.key, "position": position,
                            "anchor": recipient["final_anchor_id"], "donor_example": donor,
                            "same_role_donor_example": same, "source_active": support[driver.gate],
                            "receiver_active": c["clean_active"], "peers": peer_info,
                            "peer_support": [support[ComponentId.from_key(p).gate] for p in peer_info],
                            "donor_support": measured[donor, source.key]["active"],
                            "donor_interchange_eligible": donor_eligible,
                            "same_role_interchange_eligible": same_eligible,
                            "same_role_donor_support": measured[same, source.key]["active"],
                            "clean_coefficient": clean,
                            "clean_capture_delta_normalized": abs(clean - capture) * factor / scale,
                            "delta_e": values, "delta_normalized": {k: v * factor / scale for k, v in values.items()},
                            "outside_write_max_abs": replayed["outside_write_max_abs"],
                            "requested_source_norm": replayed["requested_source_norm"],
                            "realized_source_norm": replayed["realized_source_norm"],
                            "admitted_mediator_write_norm": replayed.get("down_write_l2"),
                        })
    return out


def reusable_profile(root, prep_sha, checkpoint, pool, peers, task, records, backgrounds):
    """Return sealed task rows from the exact same discovery pool."""
    manifest, digest = sealed(root)
    archived_plan = json.loads((root / "pools.json").read_text())
    controls = json.loads((root / "control_candidates.json").read_text())
    expected_controls = {m: [c.key for c in cs] for m, cs in peers.items()}
    if (
        manifest["split"] != "discovery" or not manifest["pilot"]
        or manifest["preparedSha256"] != prep_sha or manifest["checkpointSha256"] != checkpoint
        or len(archived_plan) != 1 or any(archived_plan[0].get(k) != v for k, v in pool.items())
        or archived_plan[0]["background_anchors"] != list(backgrounds)
        or controls != expected_controls
    ):
        raise ValueError("archived pilot pool differs from full discovery inputs")
    observed = list(jsonl(root / "components.jsonl"))
    candidates = list(jsonl(root / "control_discovery.jsonl"))
    expected_points = {
        (rec["example"]["id"], label, point["anchor_id"], c.key)
        for rec, label, point, _ in point_rows(records, task)
        for c in (c for ms in MEMBERS.values() for c in ms)
    }
    observed_points = {(r["example"], r["position"], r["anchor"], r["component"]) for r in observed}
    if (
        expected_points != observed_points or len(observed) != len(observed_points)
        or any(r["pool"] != pool["pool"] for r in observed)
    ):
        raise ValueError("reused component rows do not cover the archived planned anchors")
    candidate_ids = {
        (e["id"], model)
        for record in records if (e := record["example"])["surface"] == "day_month"
        and e["role"] in {"calendar", "warehouse"} for model in MODEL_ORDER
    }
    if (
        candidate_ids != {(r["example"], r["model"]) for r in candidates}
        or len(candidates) != len(candidate_ids)
    ):
        raise ValueError("reused controls do not cover the archived planned anchors")
    return observed, candidates, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "output", "background"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("discovery", "heldout"), required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--reuse-pilot", type=Path)
    parser.add_argument("--max-pools", type=int)
    args = parser.parse_args()
    if (args.split == "heldout") != bool(args.cohort) or (args.max_pools and args.split != "discovery"):
        parser.error("confirmation requires complete discovery freeze and cannot truncate pools")
    if args.reuse_pilot and (args.max_pools or args.split != "discovery"):
        parser.error("sealed pilot profile reuse applies only to complete discovery")
    started = time.monotonic()
    spec, ref = read_contract(args.config)
    prep, prep_sha = sealed(args.prepared)
    if (
        prep["dataset"] != design.DATASET
        or prep["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
        or prep["configSha256"] != sha256_file(args.config)
        or prep["backgroundSha256"] != sha256_file(args.background / "manifest.json")
    ):
        raise ValueError("frozen Experiment A input provenance changed")
    rows = {r["example"]["id"]: r for r in jsonl(args.prepared / f"{args.split}.jsonl")}
    plan = json.loads((args.prepared / "pools.json").read_text())[args.split]
    if args.max_pools:
        if args.max_pools < 1:
            parser.error("max-pools must be positive")
        plan = plan[:args.max_pools]
    frozen = None
    if args.cohort:
        previous, discovery_sha = sealed(args.cohort)
        if previous["split"] != "discovery" or previous["preparedSha256"] != prep_sha or previous["pilot"]:
            raise ValueError("confirmation requires the frozen complete discovery cohort")
        frozen = json.loads((args.cohort / "frozen_controls.json").read_text())
    else:
        discovery_sha = None
    args.output.mkdir()
    importance, reps = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    peers = {m: archive_peers(reps, MEMBERS[m][0]) for m in MODEL_ORDER}
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream-state")
    observed, control_results, cases, exact, pool_records = [], [], [], [], []
    reused_sha = None
    try:
        for pool_index, pool in enumerate(plan):
            since = time.monotonic()
            records = [rows[e] for e in pool["example_ids"]]
            task = task_pool_from_verified(records, mechanism=design.DATASET)
            if task.anchor_count != pool["task_anchors"]:
                raise ValueError("prepared pool anchor count changed")
            path = args.background / pool["background"]
            if sha256_file(path) != pool["background_sha256"]:
                raise ValueError("frozen background pool changed")
            with gzip.open(path, "rt") as handle:
                bg = AlignedAnchorPool.from_payload(json.load(handle))
            full = merge_task_and_background(task, bg, pool_anchors=2048)
            background_ids = full.anchor_ids[task.anchor_count:]
            if args.reuse_pilot and pool_index == 0:
                data, control, reused_sha = reusable_profile(
                    args.reuse_pilot, prep_sha, ref["checkpoint_manifest_sha256"], pool,
                    peers, task, records, background_ids,
                )
                print(f"reused sealed first pilot pool {pool['pool']}", flush=True)
            else:
                encoded = backend.encode_aligned_pool(full)
                for site in SITES:
                    support = encoded.pool.gates[site]
                    if int(support.sum()) != 2048 * 32 or not torch.equal(support, encoded.continuous[site] > 0):
                        raise ValueError("joint natural BatchTopK support invariant failed")
                data, control = collect_pool(backend, task, encoded, point_rows(records, task),
                                             peers, importance, pool["pool"])
            cases.extend(records)
            observed.extend(data)
            control_results.extend(control)
            pool_records.append({
                **pool, "background_anchors": list(background_ids),
                "reused_pilot_manifest_sha256": reused_sha if pool_index == 0 else None,
                "elapsed_seconds": time.monotonic() - since,
            })
            print(f"measured pool {pool['pool']}: {len(records)} prompts, {time.monotonic() - since:.1f}s",
                  flush=True)
        if frozen is None:
            frozen = freeze_controls(peers, control_results)
        exact = effect_rows(backend, cases, observed, peers, control_results, frozen, importance,
                            spec["causal_recipients"], spec["seed"])
        backend_report = backend.provenance()
    finally:
        backend.close()
    _write_jsonl(args.output / "components.jsonl", observed)
    _write_jsonl(args.output / "causal.jsonl", exact)
    _write_jsonl(args.output / "control_discovery.jsonl", control_results)
    write_json(args.output / "control_candidates.json", {m: [c.key for c in cs] for m, cs in peers.items()})
    write_json(args.output / "frozen_controls.json", frozen)
    write_json(args.output / "pools.json", pool_records)
    filenames = ("components.jsonl", "causal.jsonl", "control_discovery.jsonl", "control_candidates.json",
                 "frozen_controls.json", "pools.json")
    metadata = {
        "dataset": design.DATASET, "split": args.split, "pilot": args.max_pools is not None,
        "preparedSha256": prep_sha, "discoveryManifestSha256": discovery_sha,
        "reusedPilotManifestSha256": reused_sha,
        "checkpointSha256": ref["checkpoint_manifest_sha256"], "components": CIRCUITS,
        "controlCandidates": {m: len(cs) for m, cs in peers.items()},
        "models": prep["models"], "backend": backend_report,
        "resource": {
            "slurmJobId": os.environ.get("SLURM_JOB_ID"), "seconds": time.monotonic() - started,
            "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
            "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "pools": len(plan), "prompts": len(cases), "families": len({r["example"]["group"] for r in cases}),
            "profileRows": len(observed), "causalRows": len(exact),
        },
        "driverSha256": sha256_file(Path(__file__)),
        "replaySha256": sha256_file(Path(__file__).parents[1] / "v3" / "temporal_context_replay.py"),
    }
    seal(args.output, metadata, filenames)
    print(json.dumps(metadata["resource"]), flush=True)


if __name__ == "__main__":
    main()
