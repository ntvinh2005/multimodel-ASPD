"""Measure a frozen Temporal split with natural ASPD pools and targeted same-anchor Taylor records."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import resource
import time
from collections import defaultdict
from itertools import chain, islice
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.collect_aspd_semantic_contributions import gated_coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options, jsonl
from aspd.multimodel.cli.measure_induction_query import _bundle_target, _measure
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.cli.prepare_temporal import dataset_for
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId, GateId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    merge_task_and_background,
    subset_pool,
    task_pool_from_verified,
)
from aspd.multimodel.v3.temporal import DATASET, SEEDS

CONDITIONAL_DATASET = "temporal-conditional-computation-v1"
SMOKE_GRAPHS = {("binding", "day_month"), ("format", "day_month_year"),
                ("constraint", "thirty_day_invalid"), ("interval", "biography")}


def checked_artifact(root, seal, identity, dataset=DATASET):
    manifest_path = root / "manifest.json"
    if (root / seal).read_text().strip() != sha256_file(manifest_path):
        raise ValueError("artifact seal mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["dataset"] != dataset or manifest["checkpointSha256"] != identity:
        raise ValueError("Temporal dataset or checkpoint mismatch")
    return manifest


def checked_file(root, manifest, name):
    if sha256_file(root / name) != manifest["artifacts"][name]:
        raise ValueError(f"artifact digest mismatch: {name}")
    return root / name


def marked_firings(encoded, rows):
    marked_indices = []
    index = 0
    for row in rows:
        required = set(row["required_boundaries"])
        for anchor in row["alignment"]["anchors"]:
            if anchor["character_boundary"] in required:
                marked_indices.append(index)
            index += 1
    return {site: encoded.pool.gates[site][marked_indices].sum(0).cpu() for site in SITES}


def choose_components(firings, reps, importance, seed_keys=SEEDS, explicit=()):
    """Freeze the archive representative cohort using discovery and no held-out scores."""
    seeds = [GateId.from_key(g) for g in seed_keys]
    gates = []
    for site, active in firings.items():
        usage = importance.gate_fire_counts(site).cpu().float()
        score = active / (usage + 1).sqrt()
        candidates = sorted(range(len(score)), key=lambda i: (-float(score[i]), i))
        gates.extend([
            GateId(site, i) for i in candidates if active[i] >= 2
            and any(reps.get((GateId(site, i), model)) for model in MODEL_ORDER)
            and GateId(site, i) not in seeds
        ][:8])
    archived = {component for gate in (*seeds, *gates) for model in MODEL_ORDER
                for component in reps.get((gate, model), ())}
    return tuple(sorted(archived | {ComponentId.from_key(key) for key in explicit}))


def component_table(backend, components, importance, reps):
    table = {}
    for model in MODEL_ORDER:
        factors = backend.factors(model)
        for comp in components:
            if comp.model != model:
                continue
            stats = importance[comp.matrix]
            norm = float(factors[comp.matrix][0][comp.feature].float().norm())
            if not math.isfinite(norm) or not math.isfinite(stats.sigma) or stats.sigma <= 0:
                raise ValueError(f"invalid factor norm or output scale: {comp.key}")
            table[comp.key] = {
                "id": comp.key, "model": model, "gate": comp.gate.key, "layer": comp.matrix.layer,
                "matrix": comp.matrix.matrix, "beta": float(stats.beta[comp.feature]),
                "writeNorm": norm, "sigma": stats.sigma,
                "representative": comp in reps.get((comp.gate, model), ()),
            }
    return table


def pool_positions(rows, encoded, pool):
    flat = []
    examples = []
    for row in rows:
        positions = []
        example = {**row["example"], "pool": pool, "positions": positions, "behavior": {}}
        role_at = defaultdict(list)
        for mark in row["example"]["spans"]:
            role_at[mark["stop"]].append(mark["role"])
        for anchor in row["alignment"]["anchors"]:
            ix = len(flat)
            if anchor["anchor_id"] != encoded.pool.anchor_ids[ix]:
                raise ValueError("pool anchor order changed")
            position = {
                "anchor_id": anchor["anchor_id"], "pool": pool, "row": ix,
                "character_boundary": anchor["character_boundary"],
                "prefixSha256": anchor["canonical_prefix_sha256"],
                "native": anchor["positions"], "roles": role_at[anchor["character_boundary"]],
                "final": anchor["anchor_id"] == row["final_anchor_id"],
            }
            for site in SITES:
                active = encoded.pool.gates[site][ix].nonzero(as_tuple=True)[0]
                values = encoded.continuous[site][ix, active]
                position[site] = {"active_gate_ids": active.tolist(), "values": values.tolist()}
            positions.append(position)
            flat.append(position)
        examples.append(example)
    return examples, flat


def native_measure(backend, task_inputs, rows, examples, components, support):
    values = np.empty((len(support["pre"]), len(components)), dtype=np.float32)
    by_matrix = defaultdict(list)
    for column, component in enumerate(components):
        by_matrix[component.matrix].append((column, component.feature))
    for model in MODEL_ORDER:
        inputs = task_inputs[model]
        model_net = backend.source_model(model)
        factors = backend.factors(model)
        specs = [s for s in backend.hook_specs(model) if s.matrix in by_matrix]
        for start in range(0, len(rows), 12):
            stop = min(start + 12, len(rows))
            indexes = ((inputs.anchor_document >= start) & (inputs.anchor_document < stop)).nonzero(as_tuple=True)[0]
            batch = inputs.subset(indexes.tolist()).to(backend.device)
            with torch.inference_mode():
                if specs:
                    captures = capture_matrix_io(model_net, batch, specs)
                    for matrix, (matrix_input, _) in captures.items():
                        columns, features = zip(*by_matrix[matrix], strict=True)
                        block = gated_coefficients(matrix_input, factors[matrix][1][list(features)],
                                                   support[matrix.site][indexes][:, features].to(backend.device))
                        values[np.ix_(indexes.numpy(), columns)] = block.cpu().numpy()
                    del captures
                targets = [i for i in range(start, stop) if rows[i]["example"]["expected"] is not None]
                if not targets:
                    continue
                query_docs = [i - start for i in targets]
                native = [rows[i]["models"][model] for i in targets]
                pos = torch.tensor([x["prediction_token_index"] for x in native], device=backend.device)
                logits = model_net(input_ids=batch.input_ids[query_docs], attention_mask=batch.attention_mask[query_docs],
                                   use_cache=False).logits[torch.arange(len(targets), device=backend.device), pos].float()
                if not bool(logits.isfinite().all()):
                    raise ValueError(f"nonfinite behavior logits: {model}")
                probs = logits.softmax(-1)
                for i, row_index in enumerate(targets):
                    labels = native[i]["candidate_token_ids"]
                    observations = {key: {"tokenId": tid, "logit": float(logits[i, tid]), "probability": float(probs[i, tid])}
                                    for key, tid in labels.items()}
                    best = max(observations, key=lambda k: observations[k]["logit"])
                    expected = examples[row_index]["expected"]
                    examples[row_index]["behavior"][model] = {
                        "candidateChoice": best, "correct": best == expected, "candidates": observations,
                        "margin": observations[expected]["logit"] - max(
                            obs["logit"] for key, obs in observations.items() if key != expected),
                        "topToken": int(logits[i].argmax()),
                    }
    if not np.isfinite(values).all():
        raise ValueError("component values are not finite")
    return values


def planned_graphs(backend, rows, examples, reps, importance, graph, smoke, *,
                   dataset=DATASET, seed_keys=SEEDS, smoke_graphs=SMOKE_GRAPHS, frozen=None, competent=None):
    requested, support_rows, prepared = {}, [], []
    seed_order = {gate: rank for rank, gate in enumerate(seed_keys)}
    indices = {f"{index:03d}" for index in graph.get("group_indices", (graph["group_index"],))}
    for row, example in zip(rows, examples, strict=True):
        family = example["family"]
        local_indices = ({f"{i:03d}" for i in graph["conditional_group_indices"][family]}
                         if competent is not None else indices)
        if example["group_id"].split("/")[-1] not in local_indices:
            continue
        if smoke and competent is None and (family, example["condition"]) not in smoke_graphs:
            continue
        selected_models = MODEL_ORDER
        if competent is not None:
            meta = example["metadata"]
            selected_models = [model for model in MODEL_ORDER
                               if (meta["hypothesis"], str(meta["probe"]), model) in competent]
            if not selected_models:
                continue
        anchors = [p for p in example["positions"] if p["roles"]]
        if competent is not None:
            anchors = [p for p in anchors if "source" in p["roles"]]
        if smoke and dataset != DATASET:
            anchors = [p for p in anchors if "source" in p["roles"]]
        if not smoke and example["expected"]:
            anchors.append(example["positions"][-1])
        if not anchors:
            continue
        prepared.append(row)
        for position in anchors[:1] if smoke else anchors:
            anchor = position["anchor_id"]
            per_model = {}
            ranks = [(values, GateId(site, gate)) for site in SITES
                     for gate, values in zip(position[site]["active_gate_ids"], position[site]["values"], strict=True)]
            ranks.sort(key=lambda pair: (
                0 if competent is not None else seed_order.get(pair[1].key, len(seed_keys)), -pair[0], pair[1],
            ))
            for model in selected_models:
                per_model[model] = [
                    comp for _, gate in ranks for comp in reps.get((gate, model), ())
                    if frozen is None or comp.key in frozen
                ][:graph["targets_per_model_anchor"]]
            requested[anchor] = per_model
            support_rows.append(position)
    if not support_rows:
        return {}
    task = task_pool_from_verified(prepared, mechanism=dataset)
    subset = subset_pool(task, [task.anchor_ids.index(row["anchor_id"]) for row in support_rows])
    # The existing Taylor helper consumes one shared gate request and a representative map.
    # Replay each anchor once so that its target quota applies to its own active gates.
    output = {}
    for ix, position in enumerate(support_rows):
        anchor = position["anchor_id"]
        per_model = requested[anchor]
        selected_reps = defaultdict(tuple)
        for model, targets in per_model.items():
            for component in targets:
                selected_reps[component.gate, model] += (component,)
        replay = {**position, "model_positions": {m: p["token_index"] for m, p in position["native"].items()}}
        results, norms = _measure(backend, subset_pool(subset, [ix]), [replay],
                                  {anchor: {gate for gate, _ in selected_reps}},
                                  defaultdict(tuple, selected_reps), importance)
        output[anchor] = {
            model: [_bundle_target(c, results[anchor][c], norms[c], importance) for c in per_model[model]]
            for model in per_model
        }
    return output


def evaluate(args):
    started = time.monotonic()
    spec, ref = read_contract(args.config)
    if (spec["graph"]["k_par"], spec["graph"]["tau"]) != (10, 0):
        raise ValueError("Temporal graph configuration differs from the approved parent rule")
    module = dataset_for(spec)
    dataset = module.DATASET
    graph = dict(spec["graph"])
    if args.limit not in (None, 1) and (dataset != CONDITIONAL_DATASET or args.limit != 4):
        raise ValueError("Only the D/E calibration supports four pools")
    if args.graph_group:
        if (dataset == CONDITIONAL_DATASET or args.limit is not None
                or any(g<0 or g>=spec["dataset"]["groups_per_subset_per_split"] for g in args.graph_group)):
            raise ValueError("Graph group overrides must be declared only for full runs")
        graph["group_indices"] = sorted(set(args.graph_group))
    graph_groups = graph.get("conditional_group_indices", graph.get("group_indices", [graph["group_index"]]))
    identity = ref["checkpoint_manifest_sha256"]
    prep = checked_artifact(args.prepared, "PREPARED", identity, dataset)
    if prep["configSha256"] != sha256_file(args.config):
        raise ValueError("the prepared split was generated under another configuration")
    competence, competence_sha = None, None
    if dataset == CONDITIONAL_DATASET:
        if args.behavior_screen is None:
            raise ValueError("D/E circuit measurement requires a frozen discovery behavioral screen")
        evidence = json.loads(args.behavior_screen.read_text())
        if (evidence["dataset"] != dataset or evidence["split"] != "discovery"
                or evidence["preparationSha256"] != sha256_file(args.prepared / "manifest.json")
                or evidence["settings"] != spec["behavioral_screen"]):
            raise ValueError("Behavioral screen belongs to a different preparation or protocol")
        competence = {(r["hypothesis"], r["probe"], r["model"]) for r in evidence["operations"].values() if r["eligible"]}
        if not competence:
            raise ValueError("No behavioral operation passed the prerequisite")
        competence_sha = sha256_file(args.behavior_screen)
    if args.split == "heldout" and (args.cohort is None or args.limit is not None):
        raise ValueError("held-out requires the complete, sealed discovery run and frozen cohort")
    rows = list(jsonl(checked_file(args.prepared, prep, f"{args.split}.jsonl")))
    pools = json.loads(checked_file(args.prepared, prep, "pools.json").read_text())[args.split]
    by_id = {row["example"]["example_id"]: row for row in rows}
    if sorted(by_id) != sorted(x for pool in pools for x in pool):
        raise ValueError("Temporal pool membership changed")
    cohort = None
    frozen_targets = None
    if dataset != DATASET and args.split == "heldout":
        if args.frozen_targets is None:
            raise ValueError("Phase 2 confirmation requires a frozen discovery graph-target contract")
        contract = json.loads(args.frozen_targets.read_text())
        if (contract["dataset"] != dataset or contract["plannedGraphGroups"] != graph_groups
                or contract.get("behaviorScreenSha256") != competence_sha
                or contract["discoveryManifestSha256"] != sha256_file(args.cohort / "manifest.json")):
            raise ValueError("Frozen graph targets came from a different discovery run")
        frozen_targets = set(contract["targets"])
    if args.cohort:
        frozen = checked_artifact(args.cohort, "COMPLETE", identity, dataset)
        if (frozen["split"] != "discovery" or frozen["preparationSha256"] != sha256_file(args.prepared / "manifest.json")
                or (args.split == "heldout" and not frozen["completeSplit"])):
            raise ValueError("cohort must come from this Temporal discovery split")
        cohort = json.loads(checked_file(args.cohort, frozen, "cohort.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream_state")
    importance, reps = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    components = None if cohort is None else tuple(ComponentId.from_key(c) for c in cohort)
    manifest_pools = []
    artifacts = {}
    try:
        provenance = backend.provenance()
        for key in MODEL_ORDER:
            model = dict(provenance["models"][key])
            model["id"] = model.pop("model_id")
            if model != prep["models"][key]:
                raise ValueError("source model or tokenizer revision changed")
        selected = pools[:args.limit]
        # Background from disjoint deterministic stream positions for discovery and held-out.
        skip = spec["dataset"]["background_first_pool"]
        if args.split == "heldout":
            skip += len(json.loads(checked_file(args.prepared, prep, "pools.json").read_text())["discovery"])
        def observations():
            for pool_ids, background in zip(selected, backend.aligned_pools(len(selected), skip=skip), strict=True):
                tick = time.monotonic()
                records = [by_id[key] for key in pool_ids]
                task = task_pool_from_verified(records, mechanism=dataset)
                aligned = merge_task_and_background(task, background, pool_anchors=2048)
                encoded = backend.encode_aligned_pool(aligned, capture_preprojection=True)
                for site in SITES:
                    mask = encoded.pool.gates[site]
                    if int(mask.sum()) != 2048 * 32 or not torch.equal(mask, encoded.continuous[site] > 0):
                        raise ValueError("natural support violates the fixed BatchTopK contract")
                yield tick, pool_ids, records, task, aligned, encoded

        observed = observations()
        calibrated = []
        if components is None:
            count = min(4 if dataset == CONDITIONAL_DATASET else 1, len(selected))
            calibrated = list(islice(observed, count))
            counts = [marked_firings(encoded, records) for _, _, records, _, _, encoded in calibrated]
            components = choose_components({site: sum(c[site] for c in counts) for site in SITES},
                                           reps, importance, module.SEEDS,
                                           spec.get("components", {}).get("track_also", ()))
        for number, (tick, pool_ids, records, task, aligned, encoded) in enumerate(chain(calibrated, observed)):
            if not manifest_pools:
                write_json(args.output / "cohort.json", component_table(backend, components, importance, reps))
                artifacts["cohort.json"] = sha256_file(args.output / "cohort.json")
            pool_id = f"{args.split}-{number:03d}"
            examples, positions = pool_positions(records, encoded, pool_id)
            support = {site: encoded.pool.gates[site][:task.anchor_count].cpu() for site in SITES}
            values = native_measure(backend, backend._model_inputs(task), records, examples, components, support)
            reference = encoded.preprojection_reference[:task.anchor_count].float().cpu().numpy()
            if reference.shape != (task.anchor_count, 1024) or not np.isfinite(reference).all():
                raise ValueError("pooled PRE/MID reference contract violated")
            graphs = planned_graphs(
                backend, records, examples, reps, importance, graph, args.limit is not None,
                dataset=dataset, seed_keys=module.SEEDS, smoke_graphs=getattr(module, "SMOKE_GRAPHS", SMOKE_GRAPHS),
                frozen=frozen_targets, competent=competence,
            )
            data_path = args.output / f"{pool_id}.json.gz"
            data_path.write_bytes(gzip.compress(json.dumps({
                "dataset": dataset, "checkpoint": identity, "pool": pool_id,
                "examples": examples, "graphs": graphs,
            }, allow_nan=False, ensure_ascii=False).encode(), mtime=0))
            arrays_path = args.output / f"{pool_id}.npz"
            np.savez_compressed(arrays_path, coefficients=values, reference=reference,
                                components=np.asarray([c.key for c in components]),
                                anchors=np.asarray([p["anchor_id"] for p in positions]))
            for path in (data_path, arrays_path):
                artifacts[path.name] = sha256_file(path)
            manifest_pools.append({
                "id": pool_id, "examples": pool_ids, "taskAnchors": task.anchor_count,
                "backgroundAnchors": list(aligned.anchor_ids[task.anchor_count:]),
                "graphAnchors": len(graphs), "seconds": time.monotonic() - tick,
            })
            print(f"{pool_id}: {len(examples)} examples, {task.anchor_count} anchors, {len(graphs)} graph anchors", flush=True)
    finally:
        backend.close()
    manifest = {
        "dataset": dataset, "checkpointSha256": identity, "split": args.split,
        "completeSplit": len(manifest_pools) == len(pools), "pools": manifest_pools, "artifacts": artifacts,
        "preparationSha256": sha256_file(args.prepared / "manifest.json"), "runtime": runtime_provenance(),
        "plannedGraphGroups": graph_groups,
        "calibrationPools": len(calibrated),
        **({"behaviorScreenSha256": competence_sha} if competence_sha else {}),
        "frozenTargetsSha256": sha256_file(args.frozen_targets) if args.frozen_targets else None,
        "evaluatorSha256": sha256_file(Path(__file__)), "configSha256": sha256_file(args.config),
        "backend": provenance, "elapsedSeconds": time.monotonic() - started,
        "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
        "peakGpuReservedBytes": torch.cuda.max_memory_reserved(),
    }
    write_json(args.output / "manifest.json", manifest)
    (args.output / "COMPLETE").write_text(sha256_file(args.output / "manifest.json") + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prepared", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--frozen-targets", type=Path)
    parser.add_argument("--behavior-screen", type=Path)
    parser.add_argument("--graph-group", type=int, action="append")
    parser.add_argument("--split", choices=("discovery", "heldout"), required=True)
    parser.add_argument("--limit", type=int, choices=(1, 4))
    evaluate(parser.parse_args())
