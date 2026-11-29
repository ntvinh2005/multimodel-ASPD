"""Freeze local Experiment B boundaries and replay their exact native MLP edges."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.backend import ModelInputs
from aspd.multimodel.posthoc.ids import ComponentId, MatrixId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.temporal_format import DATASET, paired_ci
from aspd.multimodel.v3.temporal_internal_edges import same_layer_mlp_responses


def eligible(u, v):
    return (u.model == v.model and u.matrix.layer == v.matrix.layer
            and u.matrix.matrix in ("mlp_gate", "mlp_up") and v.matrix.matrix == "mlp_down")


def freeze_boundaries(taylor, cohort, scales, seed):
    """Keep edges witnessed in both formats in at least two discovery pairs."""
    evidence = defaultdict(list)
    for edge in taylor:
        key = tuple(edge[k] for k in ("model", "field", "point", "source", "target"))
        evidence[key].append(edge)
    circuits, unsupported = [], []
    rng = random.Random(seed)
    for (model, field, point, source, target), rows in sorted(evidence.items()):
        grouped = defaultdict(set)
        for row in rows:
            grouped[row["group"]].add(row["format"])
        both = sorted(k for k, formats in grouped.items() if formats == {"day_first", "iso"})
        if len(both) < 2:
            continue
        a, b = map(ComponentId.from_key, (source, target))
        entry = {"model": model, "field": field, "point": point, "source": source, "target": target,
                 "groups_both_formats": both, "discovery_mean_taylor_w": float(np.mean([r["w"] for r in rows]))}
        if not eligible(a, b) or source not in scales or target not in scales:
            unsupported.append({**entry, "reason": "adapter_or_clean_scale_unavailable"})
            continue
        circuits.append(entry)

    nodes = defaultdict(list)
    for r in circuits:
        component = ComponentId.from_key(r["source"])
        nodes[r["model"], r["field"], r["point"], component.matrix.layer].append(r)
    results = []
    for (model, field, point, layer), edges in sorted(nodes.items()):
        # Partition the measured local edges into connected components.
        waiting = list(edges)
        while waiting:
            connected = [waiting.pop(0)]
            members = {connected[0]["source"], connected[0]["target"]}
            changing = True
            while changing:
                nearby = [e for e in waiting if e["source"] in members or e["target"] in members]
                changing = bool(nearby)
                connected.extend(nearby)
                members.update(c for e in nearby for c in (e["source"], e["target"]))
                waiting = [e for e in waiting if e not in nearby]
            control = {}
            available = set(scales) - members
            for member in sorted(members):
                same_matrix = [c for c in available if c.rsplit("/", 1)[0] == member.rsplit("/", 1)[0]]
                # Same projection and approximate archived beta. Freeze the random choice on discovery.
                if not same_matrix:
                    break
                nearest = sorted(same_matrix, key=lambda c: (abs(cohort[c]["beta"] - cohort[member]["beta"]), c))[:3]
                choice = rng.choice(nearest)
                control[member] = choice
                available.remove(choice)
            results.append({"id": f"mlp-{len(results):03d}", "model": model, "field": field, "point": point,
                            "layer": layer, "members": sorted(members), "edges": connected,
                            "control": control if len(control) == len(members) else None})
    return results, unsupported


def freeze(args):
    observation, obs_sha = sealed(args.discovery)
    partition, cluster_sha = sealed(args.cluster)
    if observation["split"] != "discovery" or partition["componentObservationSha256"] != obs_sha:
        raise ValueError("internal boundary nomination is discovery-only")
    table = json.loads((args.discovery / "components.json").read_text())
    cohort = {c["id"]: c for c in table}
    with np.load(args.discovery / "values.npz") as arrays:
        values = arrays["coefficient"]
    if len(values) < 2:
        raise ValueError("independent clean normalization needs at least two observations")
    scale = np.std(values.astype(np.float64), axis=0, ddof=1)
    scales = {c["id"]: float(s) for c, s in zip(table, scale, strict=True) if np.isfinite(s) and s > 0}
    edges = list(jsonl(args.cluster / "internal_taylor.jsonl"))
    candidates, unsupported = freeze_boundaries(edges, cohort, scales, args.seed)
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "boundaries.json", candidates)
    write_json(args.output / "unavailable_boundaries.json", unsupported)
    write_json(args.output / "clean_scales.json", scales)
    seal(args.output, {"dataset": DATASET, "preparedSha256": observation["preparedSha256"],
                       "patchDiscoverySha256": observation["patchDiscoverySha256"],
                       "discoveryObservationSha256": obs_sha, "discoveryClusterSha256": cluster_sha, "seed": args.seed,
                       "adapterSha256": sha256_file(Path(__file__).parents[1] / "v3" / "temporal_internal_edges.py"),
                       "validatorSha256": sha256_file(Path(__file__))},
         ["boundaries.json", "unavailable_boundaries.json", "clean_scales.json"])


def native_arm(backend, row, anchor, nodes, edges, scales):
    model = nodes[0].model
    source_model = backend.source_model(model)
    layer = nodes[0].matrix.layer
    matrices = {MatrixId(model, layer, f"mlp_{part}") for part in ("gate", "up", "down")}
    hooks = [hook for hook in backend.hook_specs(model) if hook.matrix in matrices]
    record = row["models"][model]
    token = record["positions"][anchor["point"]]["index"]
    native = torch.tensor([record["ids"][:token+1]], device=backend.device, dtype=torch.long)
    inputs = ModelInputs(native, torch.ones_like(native), torch.zeros(1, device=backend.device, dtype=torch.long),
                         torch.tensor([token], device=backend.device))
    captures = capture_matrix_io(source_model, inputs, hooks)
    mlp_paths = {hook.module_path.rsplit(".", 1)[0] for hook in hooks}
    if len(mlp_paths) != 1:
        raise ValueError("native MLP projections have incompatible operator paths")
    mlp = source_model.get_submodule(mlp_paths.pop())
    support = torch.zeros((1, backend.n_features), dtype=torch.bool, device=backend.device)
    support[:, anchor["support"]["mid"]["active_gate_ids"]] = True
    results = same_layer_mlp_responses(nodes, edges, captures=captures, factors=backend.factors(model),
                                     support={"mid": support}, scales=scales, activation=mlp.act_fn,
                                     atol=1e-5, rtol=1e-5)
    return [{**r, "patch_gate_active": bool(support[0, ComponentId.from_key(r["source"]).feature]),
             "target_gate_active": bool(support[0, ComponentId.from_key(r["target"]).feature])} for r in results]


def summarize_exact(rows, bootstrap_seed):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("status") != "measured" or not row["patch_gate_active"] or not row["target_gate_active"]:
            continue
        key = tuple(row[k] for k in ("model", "circuit", "arm", "format", "source", "receiver", "target"))
        groups[key][row["group"]].append(row["response"])
    return [
        {**dict(zip(("model", "circuit", "arm", "format", "source", "receiver", "target"), k, strict=True)),
         "response": paired_ci([np.mean(xs) for xs in groups[k].values()], seed=bootstrap_seed)}
        for k in sorted(groups)
    ]


def confirm(args):
    plan, plan_sha = sealed(args.plan)
    observations, observations_sha = sealed(args.confirmation)
    prepared, prepared_sha = sealed(args.prepared)
    if observations["split"] != "heldout" or prepared_sha != plan["preparedSha256"] or (
            observations["preparedSha256"] != prepared_sha
            or observations["patchDiscoverySha256"] != plan["patchDiscoverySha256"]):
        raise ValueError("confirmation does not match frozen Experiment B data and boundary")
    spec, reference = read_contract(args.config)
    if reference["checkpoint_manifest_sha256"] != prepared["checkpointSha256"]:
        raise ValueError("checkpoint differs from the clean boundary")
    boundaries = json.loads((args.plan / "boundaries.json").read_text())
    scales = {ComponentId.from_key(c): s for c, s in json.loads((args.plan / "clean_scales.json").read_text()).items()}
    records = {r["id"]: r for r in jsonl(args.prepared / "heldout.jsonl")}
    anchors = list(jsonl(args.confirmation / "anchors.jsonl"))
    args.output.mkdir(exist_ok=False)
    rows = []
    if boundaries:
        backend = V31CheckpointBackend(backend_options(reference), work_dir=args.output / "stream_state")
        try:
            for boundary in boundaries:
                for arm in ("candidate", "control"):
                    mapping = (dict(zip(boundary["members"], boundary["members"], strict=True))
                               if arm == "candidate" else boundary["control"])
                    if mapping is None:
                        rows.append({"model": boundary["model"], "circuit": boundary["id"], "arm": arm,
                                     "status": "no_matched_control"})
                        continue
                    nodes = [ComponentId.from_key(c) for c in mapping.values()]
                    edges = [(ComponentId.from_key(mapping[e["source"]]), ComponentId.from_key(mapping[e["target"]]))
                             for e in boundary["edges"]]
                    for anchor in anchors:
                        if ((anchor["field"], anchor["point"]) != (boundary["field"], boundary["point"])
                            or int(anchor["group"].rsplit("/", 1)[-1]) % 20 >= args.groups_per_field):
                            continue
                        record = records[anchor["id"]]
                        if record["anchors"][anchor["point"]] != anchor["anchor"]:
                            raise ValueError("replay anchor differs from its clean support")
                        meta = {**{k: anchor[k] for k in ("id", "anchor", "group", "point", "format", "pool")},
                                "model": boundary["model"], "layer": boundary["layer"],
                                "circuit": boundary["id"], "arm": arm,
                                "native_position": record["models"][boundary["model"]]["positions"][anchor["point"]]["index"]}
                        try:
                            exact = native_arm(backend, record, anchor, nodes, edges, scales)
                        except ValueError as error:
                            rows.append({**meta, "status": "isolation_unverified", "reason": str(error)})
                        else:
                            rows.extend({**meta, **r, "status": "measured"} for r in exact)
        finally:
            backend.close()
    _write_jsonl(args.output / "responses.jsonl", rows)
    write_json(args.output / "summary.json", summarize_exact(rows, spec["seed"]))
    seal(args.output, {"dataset": DATASET, "split": "heldout", "planSha256": plan_sha,
                       "confirmationObservationSha256": observations_sha, "groupsPerField": args.groups_per_field,
                       "validatorSha256": sha256_file(Path(__file__))}, ["responses.jsonl", "summary.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    plan = sub.add_parser("freeze")
    score = sub.add_parser("confirm")
    for field in ("discovery", "cluster", "output"):
        plan.add_argument("--" + field, type=Path, required=True)
    plan.add_argument("--seed", type=int, default=731027)
    for field in ("config", "prepared", "plan", "confirmation", "output"):
        score.add_argument("--" + field, type=Path, required=True)
    score.add_argument("--groups-per-field", type=int, required=True)
    args = parser.parse_args()
    if args.mode == "confirm" and not 1 <= args.groups_per_field <= 20:
        parser.error("invalid matched confirmation group budget")
    (freeze if args.mode == "freeze" else confirm)(args)


if __name__ == "__main__":
    main()
