"""Measure A2 clean readouts, local Taylor edges and fixed-routing number swaps."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import resource
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_temporal_context_roles import MEMBERS, matrix_data, point_rows
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.edges import edge_scores_for_group
from aspd.multimodel.posthoc.ids import SITES, ComponentId
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    merge_task_and_background,
    task_pool_from_verified,
)
from aspd.multimodel.v3.production_stream import AlignedAnchorPool
from aspd.multimodel.v3.temporal_context_replay import Intervention, replay
from aspd.multimodel.v3.temporal_number_month import DATASET
from aspd.multimodel.v3.temporal_number_month_attention import capture_layers, span_delta

# Holding the month fixed in both directions separates a generic perturbation
# from transfer toward the alternative natural-number readout.
PRIMARY = [(f"n{i}_m{j}", f"n{1 - i}_m{j}") for j in range(2) for i in range(2)]
SECONDARY = [("n0_m0", "n2_m0"), ("n0_m1", "n2_m1")]


def final_position(record, model):
    return record["marked"]["complete"]["positions"][model]["token_index"]


def factor_scale(factors, importance, component):
    return (
        float(factors[component.matrix][0][component.feature].norm())
        / importance[component.matrix].sigma
    )


def measure_pool(backend, records, encoded, task, importance, pool, saved):
    points = point_rows(records, task)
    indexes = sorted({idx for _r, _name, _point, idx in points})
    output = []
    for rec, name, _p, idx in points:
        if name == "complete":
            saved[rec["example"]["id"]] = {
                site: encoded.pool.gates[site][idx].cpu() for site in SITES
            }
    for model in MODEL_ORDER:
        members = MEMBERS[model][:4]
        factors = backend.factors(model)
        inputs = matrix_data(backend, task, indexes, model, members)
        readings, scales = {}, {}
        for component in members:
            selected = torch.stack([inputs[component.matrix][index] for index in indexes])
            readings[component] = dict(
                zip(
                    indexes,
                    (selected @ factors[component.matrix][1][component.feature]).tolist(),
                    strict=True,
                )
            )
            scales[component] = factor_scale(factors, importance, component)
        for record, name, point, idx in points:
            e = record["example"]
            for c in members:
                active = bool(encoded.pool.gates[c.gate.site][idx, c.feature])
                read = readings[c][idx]
                output.append(
                    {
                        "model": model,
                        "family": e["group"],
                        "example": e["id"],
                        "condition": e["condition"],
                        "role": e["role"],
                        "day": e["day"],
                        "month": e["month"],
                        "anchor": point["anchor_id"],
                        "point": name,
                        "position": point["positions"][model]["token_index"],
                        "number_positions": record["native_number"][model],
                        "component": c.key,
                        "active": active,
                        "continuous": float(encoded.continuous[c.gate.site][idx, c.feature]),
                        "projection": read,
                        "coefficient": read * active,
                        "ungated_normalized": scales[c] * read,
                        "normalized_signed": scales[c] * read * active,
                        "pool": pool,
                    }
                )
    return output


def edge_rows(backend, task, encoded, chosen, importance):
    out = []
    anchors = [task.anchor_ids[i] for i in chosen]
    masks = {s: encoded.pool.gates[s][chosen].to(backend.device) for s in SITES}
    for model in MODEL_ORDER:
        _o, first, down, terminal = MEMBERS[model][:4]
        inputs = backend._model_inputs(task)[model]
        parent = {down: first, terminal: down}
        for offset in range(0, len(chosen), 2):
            rows = chosen[offset : offset + 2]
            source = {s: mask[offset : offset + len(rows)] for s, mask in masks.items()}
            requests = {c: source[c.gate.site][:, c.feature] for c in parent}
            factors = backend.factors(model)
            for edge in edge_scores_for_group(
                backend.source_model(model),
                inputs.subset(rows).to(backend.device),
                anchors[offset : offset + len(rows)],
                source,
                backend.hook_specs(model),
                factors,
                requests,
            ):
                c = edge.downstream
                upstream = parent[c]
                index = edge.upstream.index(upstream) if upstream in edge.upstream else None
                e = float(edge.scores[index]) if index is not None else None
                out.append(
                    {
                        "model": model,
                        "anchor": edge.anchor_id,
                        "source": upstream.key,
                        "receiver": c.key,
                        "coefficient": edge.coefficient,
                        "signed_E": e,
                        "normalized_w": abs(e) * factor_scale(factors, importance, c)
                        if e is not None
                        else None,
                        "evidence": "same-anchor Taylor",
                    }
                )
    return out


def o_candidates(backend, model, reps):
    old, _first, down, _terminal = MEMBERS[model][:4]
    # Preserve the validated native boundary and add nearby O matrices before
    # the MLP rather than limiting the search to the historic O/7419 write.
    specs = {
        s.matrix.layer: s
        for s in backend.hook_specs(model)
        if s.matrix.matrix == "o"
        and s.matrix.is_upstream_of(down.matrix)
        and s.matrix.layer >= min(old.matrix.layer, down.matrix.layer - 3)
    }
    archived = {
        c
        for cs in reps.values()
        for c in cs
        if c.model == model and c.matrix.matrix == "o" and c.matrix.layer in specs
    }
    if old.matrix.layer in specs:
        archived.add(old)
    selected = {layer: sorted(c for c in archived if c.matrix.layer == layer) for layer in specs}
    return {layer: spec for layer, spec in specs.items() if selected[layer]}, selected


def capture_groups(backend, model, groups, specs):
    net = backend.source_model(model)
    net.set_attn_implementation("eager")
    out = {}
    for family, group in groups.items():
        out[family] = {}
        for key, row in group.items():
            if key.startswith(("n", "paraphrase", "code", "quantity")) and key not in (
                "nonmonth",
                "numeric",
            ):
                final = final_position(row, model)
                ids = row["models"][model]["input_ids"][: final + 1]
                native, parity = capture_layers(net, ids, specs, backend.device)
                out[family][key] = (native, parity)
    return out


def swap(receiver, donor, layer, model, group, captures):
    rec = group[receiver]
    c, _ = captures[receiver]
    d = None if donor is None else captures[donor][0][layer]
    positions = rec["native_number"][model]
    donor_positions = None if donor is None else group[donor]["native_number"][model]
    return span_delta(c[layer], final_position(rec, model), positions, d, donor_positions)


def candidate_scan(model, groups, captures, candidates, saved, factors, importance):
    down = MEMBERS[model][2]
    ranks, head_rows = defaultdict(lambda: defaultdict(list)), []
    for family, group in groups.items():
        for rec, donor in PRIMARY:
            eid, did = (group[key]["example"]["id"] for key in (rec, donor))
            if not (
                saved[eid][down.gate.site][down.feature]
                and saved[did][down.gate.site][down.feature]
            ):
                continue
            for layer, components in candidates.items():
                if not components:
                    continue
                f = [c.feature for c in components]
                active = saved[eid]["mid"][f] & saved[did]["mid"][f]
                deltas = swap(rec, donor, layer, model, group, captures[family])
                u, v = factors[components[0].matrix]
                e = (v[f] @ deltas.flatten()).abs() * (
                    u[f].norm(dim=1) / importance[components[0].matrix].sigma
                )
                for c, on, magnitude in zip(components, active.tolist(), e.tolist(), strict=True):
                    if on:
                        ranks[c][family].append(magnitude)
                if rec in ("n0_m0", "n0_m1"):
                    trace, parity = captures[family][rec]
                    head_rows.append(
                        {
                            "family": family,
                            "model": model,
                            "case": rec,
                            "donor_case": donor,
                            "O_layer": layer,
                            "source_positions": group[rec]["native_number"][model],
                            "receiver_position": final_position(group[rec], model),
                            "recipient_span_mass_by_head": trace[layer]
                            .weights[
                                :,
                                final_position(group[rec], model),
                                group[rec]["native_number"][model],
                            ]
                            .float()
                            .sum(-1)
                            .tolist(),
                            "swapped_value_message_l2_by_head": deltas.norm(dim=1).tolist(),
                            "P_at_V_max_abs": parity[layer],
                        }
                    )
    sorted_ranks = sorted(
        ((len(rows), median(median(x) for x in rows.values()), c.key) for c, rows in ranks.items()),
        key=lambda t: (-t[0], -t[1], t[2]),
    )
    return [
        {"joint_families": n, "median_normalized_signal": strength, "component": key}
        for n, strength, key in sorted_ranks
    ], head_rows


def random_write(vector, seed):
    rng = torch.Generator(device=vector.device).manual_seed(seed)
    direction = torch.randn(vector.shape, generator=rng, device=vector.device)
    return direction * (vector.norm() / direction.norm())


def read_delta(trace, pos, delta, read):
    native = trace.head_output[pos].flatten()
    patched = (native.float() + delta.flatten()).to(native.dtype).float()
    return (patched - native.float()) @ read


def exact_cases(backend, model, groups, captured, candidates, saved, profiles, importance, source):
    _, first, down, terminal = MEMBERS[model][:4]
    factors = backend.factors(model)
    specs = backend.hook_specs(model)
    device = backend.device
    layer = source.matrix.layer
    wu, rv = factors[source.matrix]
    out = []
    for family, group in groups.items():
        for rec, donor in PRIMARY + SECONDARY:
            r, d = group[rec], group[donor]
            eid, did = r["example"]["id"], d["example"]["id"]
            active = bool(saved[eid]["mid"][source.feature] & saved[did]["mid"][source.feature])
            trace, parity = captured[family][rec]
            pos = final_position(r, model)
            prefix = r["models"][model]["input_ids"][: pos + 1]
            arms = {}
            donors = {"identity": rec, "cross_number": donor, "remove_number": None}
            if rec == "n0_m0" and donor == "n1_m0":
                donors.update(
                    {
                        "same_number_paraphrase": "paraphrase0",
                        "same_number_code": "code0",
                        "code_other_number": "code1",
                        "quantity_other_number": "quantity1",
                    }
                )
            for name, key in donors.items():
                raw = swap(rec, key, layer, model, group, captured[family])
                arms[name] = (
                    read_delta(trace[layer], pos, raw, rv[source.feature]) * wu[source.feature]
                )
            target = arms["cross_number"]
            seed = int(hashlib.sha256(f"{eid}/{model}".encode()).hexdigest()[:12], 16)
            arms["norm_matched"] = random_write(target, seed)
            arms["restore_down"] = target
            controls = [
                c for c in candidates[layer] if c != source and saved[eid]["mid"][c.feature]
            ]
            # Match a same-matrix learned output direction and edit size. Choose
            # from active peers with a comparable clean rank-one write norm.
            if controls:
                native = trace[layer].head_output[pos].flatten().float()
                norm = float(target.norm())
                controls = [
                    c
                    for c in controls
                    if abs(
                        float(
                            wu[c.feature]
                            @ wu[source.feature]
                            / (wu[c.feature].norm() * wu[source.feature].norm()).clamp_min(1e-20)
                        )
                    )
                    < 0.85
                ]
                if controls:
                    features = [c.feature for c in controls]
                    strength = (rv[features] @ native).abs() * wu[features].norm(dim=1)
                    index = (strength - norm).abs().argmin().item()
                    peer = controls[index]
                    # Follow the sign of this peer's read of the same number swap.
                    peer_delta = read_delta(
                        trace[layer],
                        pos,
                        swap(rec, donor, layer, model, group, captured[family]),
                        rv[peer.feature],
                    )
                    sign = torch.sign(peer_delta)
                    if not bool(sign):
                        sign = torch.ones((), device=device)
                    arms["learned_active_norm_matched"] = (
                        sign
                        * wu[peer.feature]
                        * (target.norm() / wu[peer.feature].norm().clamp_min(1e-20))
                    )
                else:
                    peer = None
            else:
                peer = None
            receiver_tuple = (first, down, terminal)
            support = {
                c.gate: bool(saved[eid][c.gate.site][c.feature]) for c in (*receiver_tuple, source)
            }
            interventions = [
                Intervention(
                    name, source, float(active), restore=name == "restore_down", write_delta=value
                )
                for name, value in arms.items()
            ]
            replayed = replay(
                backend.source_model(model),
                specs,
                factors,
                prefix,
                pos,
                receiver_tuple,
                support,
                interventions,
                mediator=down,
            )
            for c in receiver_tuple:
                initial, *deltas = replayed["receiver"][c.key]["coefficient"]
                h = profiles[model, eid, c.key]
                drow = profiles[model, did, c.key]
                scale = factor_scale(factors, importance, c)
                out.append(
                    {
                        "model": model,
                        "family": family,
                        "recipient": eid,
                        "donor": did,
                        "arm_donors": donors,
                        "recipient_anchor": h["anchor"],
                        "donor_anchor": drow["anchor"],
                        "case": rec,
                        "donor_case": donor,
                        "recipient_token": prefix[-1],
                        "recipient_number_positions": r["native_number"][model],
                        "donor_number_positions": d["native_number"][model],
                        "receiver_position": pos,
                        "source": source.key,
                        "receiver": c.key,
                        "source_joint_active": active,
                        "receiver_active": support[c.gate],
                        "donor_active": drow["active"],
                        "natural_gap": (drow["coefficient"] - h["coefficient"]) * scale,
                        "clean_backend_disagreement": abs(initial - h["coefficient"]) * scale,
                        "arms": {
                            name: (v - initial) * scale
                            for name, v in zip(arms, deltas, strict=True)
                        },
                        "requested_write_l2": replayed["requested_source_norm"],
                        "actual_write_l2": replayed["realized_source_norm"],
                        "clamped_write_max_abs": replayed["outside_write_max_abs"],
                        "source_P_at_V_error": parity[layer],
                        "active_control": peer.key if peer else None,
                        "mediator_write_l2": replayed["down_write_l2"],
                    }
                )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "background", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-pools", type=int)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.max_pools is not None and (args.max_pools < 1 or args.freeze):
        parser.error("pool capping is a benchmark-only operation")
    start = monotonic()
    spec, ref = read_contract(args.config)
    prep, prep_sha = sealed(args.prepared)
    if (
        prep["dataset"] != DATASET
        or prep["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
        or prep["configSha256"] != sha256_file(args.config)
        or prep["backgroundSha256"] != sha256_file(args.background / "manifest.json")
    ):
        raise ValueError("A2 input provenance changed")
    split = "heldout" if args.freeze else "discovery"
    frozen, freeze_sha = sealed(args.freeze) if args.freeze else ({}, None)
    if args.freeze and (
        frozen.get("preparedSha256") != prep_sha or not frozen.get("eligibleModels")
    ):
        raise ValueError("independent confirmation requires an eligible, sealed discovery decision")
    all_rows = {r["example"]["id"]: r for r in jsonl(args.prepared / f"{split}.jsonl")}
    plan = json.loads((args.prepared / "pools.json").read_text())[split][: args.max_pools]
    args.output.mkdir()
    importance, reps = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream-state")
    observed, taylor, causal, heads = [], [], [], []
    saved, groups, nominations = {}, defaultdict(dict), {}
    try:
        for p_index, pool in enumerate(plan):
            tick = monotonic()
            records = [all_rows[e] for e in pool["example_ids"]]
            task_pool = task_pool_from_verified(records, mechanism=DATASET)
            filename = args.background / pool["background"]
            if (
                task_pool.anchor_count != pool["task_anchors"]
                or sha256_file(filename) != pool["background_sha256"]
            ):
                raise ValueError("A2 sealed pool changed")
            with gzip.open(filename, "rt") as source:
                bg = AlignedAnchorPool.from_payload(json.load(source))
            full = merge_task_and_background(task_pool, bg, pool_anchors=2048)
            encoded = backend.encode_aligned_pool(full)
            for site in SITES:
                support = encoded.pool.gates[site]
                if int(support.sum()) != 2048 * 32 or not torch.equal(
                    support, encoded.continuous[site] > 0
                ):
                    raise ValueError("joint natural BatchTopK support invariant failed")
            observed.extend(
                measure_pool(backend, records, encoded, task_pool, importance, pool["pool"], saved)
            )
            if p_index == 0 and args.freeze is None:
                wanted = {
                    r["final_anchor_id"] for r in records if r["example"]["condition"] == "n0_m0"
                }
                chosen = [i for i, a in enumerate(task_pool.anchor_ids) if a in wanted][:2]
                taylor.extend(edge_rows(backend, task_pool, encoded, chosen, importance))
            for row in records:
                groups[row["example"]["group"]][row["example"]["condition"]] = row
            print(
                f"joint pool {pool['pool']}: {len(records)} rows, {monotonic() - tick:.2f}s",
                flush=True,
            )
        profiles = {
            (r["model"], r["example"], r["component"]): r
            for r in observed
            if r["point"] == "complete"
        }
        for model in MODEL_ORDER:
            if args.freeze and model not in frozen["eligibleModels"]:
                continue
            specs, candidates = o_candidates(backend, model, reps)
            tick = monotonic()
            captured = capture_groups(backend, model, groups, specs)
            if args.freeze:
                source = ComponentId.from_key(frozen["eligibleModels"][model])
            else:
                ranked, discovered = candidate_scan(
                    model, groups, captured, candidates, saved, backend.factors(model), importance
                )
                nominations[model] = ranked
                heads.extend(discovered)
                if not ranked:
                    continue
                source = ComponentId.from_key(ranked[0]["component"])
            causal.extend(
                exact_cases(
                    backend,
                    model,
                    groups,
                    captured,
                    candidates,
                    saved,
                    profiles,
                    importance,
                    source,
                )
            )
            print(
                f"{model} {source.key}: {len(groups)} families, {monotonic() - tick:.2f}s",
                flush=True,
            )
        provenance = backend.provenance()
    finally:
        backend.close()
    for name, rows in (
        ("profiles", observed),
        ("taylor", taylor),
        ("causal", causal),
        ("attention", heads),
    ):
        _write_jsonl(args.output / f"{name}.jsonl", rows)
    write_json(args.output / "nominations.json", nominations)
    filenames = (
        "profiles.jsonl",
        "taylor.jsonl",
        "causal.jsonl",
        "attention.jsonl",
        "nominations.json",
    )
    metrics = {
        "slurmJobId": os.environ.get("SLURM_JOB_ID"),
        "seconds": monotonic() - start,
        "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
        "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "pools": len(plan),
        "families": len(groups),
        "profiles": len(observed),
        "replay_rows": len(causal),
    }
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": split,
            "benchmark": bool(args.max_pools),
            "preparedSha256": prep_sha,
            "freezeSha256": freeze_sha,
            "configSha256": sha256_file(args.config),
            "checkpointSha256": prep["checkpointSha256"],
            "models": prep["models"],
            "backend": provenance,
            "poolNumbers": [r["pool"] for r in plan],
            "resource": metrics,
        },
        filenames,
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
