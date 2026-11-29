"""Measure a position-resolved, model-independent ASPD cohort for the month pilot."""

from __future__ import annotations

import argparse
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aspd.multimodel.cli.discover_temporal_format_components import aligned_verified, coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_induction_query import _bundle_target, _measure
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.trace_temporal_month import capture, select_rows
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    merge_task_and_background,
    subset_pool,
    task_pool_from_verified,
)
from aspd.multimodel.v3.negation import pack_groups
from aspd.multimodel.v3.temporal_format import DATASET
from aspd.multimodel.v3.temporal_value_receivers import isolated_value_receiver

PER_MATRIX = 4
GRAPH_GROUPS = 4
TARGETS = 2


def marked_roles(anchor, coords, pair):
    indices = {m: anchor["positions"][m]["token_index"] for m in MODEL_ORDER}
    roles = []
    for key in ("month", "day", "year", "delimiter", "suffix"):
        if all(indices[m] in coords[m][pair]["source_spans"][key] for m in MODEL_ORDER):
            roles.append(key)
    for key in ("query", "question_end", "after_suffix"):
        if all(indices[m] == coords[m][pair]["destinations"].get(key) for m in MODEL_ORDER):
            roles.append(key)
    if all(indices[m] == max(coords[m][pair]["source_spans"]["month"]) for m in MODEL_ORDER):
        roles.append("month_end")
    return roles


def collect_positions(records, coords, examples):
    out, missing = {}, Counter()
    for r in records:
        example = r["example"]["example_id"]
        current = []
        for anchor in r["alignment"]["anchors"]:
            roles = marked_roles(anchor, coords, example)
            if anchor["anchor_id"] == examples[example]["anchors"]["date_completion"]:
                roles.append("date_completion")
            if roles:
                current.append({**anchor, "roles": roles, "example": example})
        seen = {role for row in current for role in row["roles"]}
        for tag in (
            "month",
            "month_end",
            "day",
            "year",
            "delimiter",
            "question_end",
            "query",
            "date_completion",
        ):
            if tag not in seen:
                missing[examples[example]["format"], tag] += 1
        out[example] = current
    return out, [
        {"format": fmt, "role": role, "prompts": n} for (fmt, role), n in sorted(missing.items())
    ]


def rank_by_matrix(gates, selected, reps, importance):
    counts = {site: gates[site][selected].sum(0).cpu().float() for site in SITES}
    score = {
        site: counts[site] / (1 + importance.gate_fire_counts(site).cpu().float()).sqrt()
        for site in SITES
    }
    buckets = defaultdict(set)
    for (gate, _), components in reps.items():
        if counts[gate.site][gate.feature] >= 2:
            for component in components:
                buckets[component.matrix].add(component)
    out = []
    for _, components in sorted(buckets.items()):
        out.extend(
            sorted(components, key=lambda c: (-float(score[c.gate.site][c.feature]), c.key))[
                :PER_MATRIX
            ]
        )
    return sorted(out)


def target_graphs(backend, task, rows, indices, members, importance, graph_groups):
    for row, i in zip(rows, indices, strict=True):
        if row["group"] not in graph_groups or row["suffix"] != -1 or row["cell"] not in ("A", "B"):
            continue
        if not {"month_end", "query", "date_completion"} & set(row["roles"]):
            continue
        request = {"anchor_id": row["anchor_id"], **row["support"]}
        model_targets = {}
        reps = defaultdict(tuple)
        for model in MODEL_ORDER:
            active = [
                c
                for c in members
                if c.model == model and c.feature in row["support"][c.gate.site]["active_gate_ids"]
            ]
            eligible = sorted(
                active, key=lambda c: (-float(importance[c.matrix].beta[c.feature]), c.key)
            )
            model_targets[model] = eligible[:TARGETS]
            for component in model_targets[model]:
                reps[component.gate, model] += (component,)
        targets = {g for g, _ in reps}
        if not targets:
            yield {**row, "status": "no_active_targets", "models": {}}
            continue
        edges, norms = _measure(
            backend,
            subset_pool(task, [i]),
            [request],
            {row["anchor_id"]: targets},
            reps,
            importance,
        )
        yield {
            **row,
            "status": "measured",
            "models": {
                k: [
                    _bundle_target(c, edges[row["anchor_id"]][c], norms[c], importance)
                    for c in values
                ]
                for k, values in model_targets.items()
            },
        }


def measure_value_receivers(backend, rows, result, members, coords, examples, groups):
    """Measure receiver-local cross-token effects on a frozen position grid."""
    by_example = defaultdict(list)
    for index, row in enumerate(rows):
        if row["group"] in groups and row["suffix"] == -1:
            by_example[row["example"]].append((index, row))
    by_matrix = defaultdict(list)
    for column, component in enumerate(members):
        if component.matrix.matrix in {"v", "o"}:
            by_matrix[(component.model, component.matrix.layer, component.matrix.matrix)].append(
                (column, component)
            )
    for model in MODEL_ORDER:
        source_model = backend.source_model(model)
        factors = backend.factors(model)
        unit = SimpleNamespace(forward_model=source_model, text_backbone=source_model.model)
        prior_impl = source_model.config._attn_implementation
        source_model.config._attn_implementation = "eager"
        try:
            for eid, marked in by_example.items():
                query = next(((j, row) for j, row in marked if "query" in row["roles"]), None)
                sources = [
                    (j, row)
                    for j, row in marked
                    if set(row["roles"]) & {"month", "day", "year", "delimiter"}
                ]
                if query is None or not sources:
                    continue
                match = coords[model][eid]
                snap, _ = capture(unit, match["native_tokens"], backend.device)
                oj, output = query
                destination = output["positions"][model]["token_index"]
                for layer, native in snap.items():
                    inputs = by_matrix[model, layer, "v"]
                    receivers = by_matrix[model, layer, "o"]
                    if not inputs or not receivers:
                        continue
                    vc, vv = zip(*inputs, strict=True)
                    oc, ov = zip(*receivers, strict=True)
                    writes = factors[vv[0].matrix][0][[c.feature for c in vv]]
                    reads = factors[ov[0].matrix][1][[c.feature for c in ov]]
                    support = torch.tensor(
                        [c.feature in output["support"]["mid"]["active_gate_ids"] for c in ov],
                        dtype=torch.bool,
                        device=backend.device,
                    )
                    for vj, row in sources:
                        position = row["positions"][model]["token_index"]
                        if position > destination:
                            raise ValueError("query receiver precedes a proposed field")
                        coeff = torch.from_numpy(result[vj, list(vc)])
                        clean, response = isolated_value_receiver(
                            native, position, destination, coeff, writes, reads, support
                        )
                        yield {
                            "model": model,
                            "layer": layer,
                            "example": eid,
                            "group": examples[eid]["group"],
                            "format": examples[eid]["format"],
                            "cell": examples[eid]["cell"],
                            "source_anchor": row["anchor_id"],
                            "target_anchor": output["anchor_id"],
                            "source_position": row["positions"][model],
                            "target_position": output["positions"][model],
                            "roles": row["roles"],
                            "v": [c.key for c in vv],
                            "o": [c.key for c in ov],
                            "source_support": [
                                c.feature in row["support"]["pre"]["active_gate_ids"] for c in vv
                            ],
                            "target_support": support.cpu().tolist(),
                            "v_coefficient": coeff.tolist(),
                            "o_clean": clean.cpu().tolist(),
                            "o_archived_clean": result[oj, list(oc)].tolist(),
                            "delta_o": response.cpu().tolist(),
                        }
        finally:
            source_model.config._attn_implementation = prior_impl


def load_native(prefix, prep, split):
    coords, checksums = {}, {}
    for model in MODEL_ORDER:
        root = prefix.with_name(prefix.name + f"-{model}")
        manifest, digest = sealed(root)
        if (manifest["preparedSha256"], manifest["model"], manifest["split"]) != (
            prep,
            model,
            split,
        ):
            raise ValueError("native pilot provenance does not match requested ASPD split")
        coords[model] = {r["id"]: r for r in jsonl(root / "coordinates.jsonl")}
        checksums[model] = digest
    return coords, checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "prepared", "native", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    parser.add_argument("--cohort", type=Path)
    args = parser.parse_args()
    if (args.split == "heldout") != bool(args.cohort):
        parser.error("held-out requires a sealed discovery cohort")
    _, ref = read_contract(args.config)
    prep_manifest, prep = sealed(args.prepared)
    if (
        prep_manifest["dataset"] != DATASET
        or ref["checkpoint_manifest_sha256"] != prep_manifest["checkpointSha256"]
    ):
        raise ValueError("month ASPD preparation uses a different checkpoint")
    started = time.monotonic()
    groups, rows = select_rows(args.prepared, args.split)
    coords, native_digests = load_native(args.native, prep, args.split)
    examples = {r["id"]: r for r in rows}
    if any(set(coords[m]) != examples.keys() for m in MODEL_ORDER):
        raise ValueError("model native cases do not match the frozen set")
    _, tokenizers = load_tokenizer_contract(ref)
    records = [aligned_verified(x, tokenizers, 192) for x in rows]
    marked, missing = collect_positions(records, coords, examples)
    assembly = defaultdict(list)
    for r in records:
        assembly[r["example"]["group_id"]].append(r)
    pools = pack_groups(list(assembly.values()), ref["batch_topk"]["task_anchor_budget_per_pool"])
    cohort_sha = None
    skip = 0
    members = None
    if args.cohort:
        previous, cohort_sha = sealed(args.cohort)
        if previous["split"] != "discovery" or previous["preparedSha256"] != prep:
            raise ValueError("frozen cohort mismatches discovery preparation")
        members = list(map(ComponentId.from_key, previous["components"]))
        skip = previous["backgroundSkip"] + previous["poolCount"]
    args.output.mkdir(exist_ok=False)
    importance, reps = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "stream_state")
    curve, marked_rows, plans, references, graphs, receivers = [], [], [], [], [], []
    try:
        for i, (chunk, bg) in enumerate(
            zip(pools, backend.aligned_pools(len(pools), skip=skip), strict=True)
        ):
            task = task_pool_from_verified(chunk, mechanism=DATASET)
            aligned = merge_task_and_background(task, bg, pool_anchors=2048)
            encoded = backend.encode_aligned_pool(aligned, capture_preprojection=True)
            support = {site: encoded.pool.gates[site][: task.anchor_count].cpu() for site in SITES}
            if any(
                int(encoded.pool.gates[s].sum()) != 2048 * 32
                or not torch.equal(encoded.pool.gates[s], encoded.continuous[s] > 0)
                for s in SITES
            ):
                raise ValueError("Firing support no longer uses the checkpoint's BatchTopK")
            positions = [a for example in task.document_ids for a in marked[example]]
            indices = {a: j for j, a in enumerate(task.anchor_ids)}
            selected = [indices[a["anchor_id"]] for a in positions]
            if members is None:
                members = rank_by_matrix(support, selected, reps, importance)
                if not members:
                    raise ValueError("selected pool has no active archive representatives")
            result = coefficients(backend, task, support, members)[selected]
            curve.append(result)
            references.append(encoded.preprojection_reference[selected].float().cpu().numpy())
            tagged = []
            for pos, j in zip(positions, selected, strict=True):
                e = examples[pos["example"]]
                sparse = {}
                for site in SITES:
                    active = support[site][j].nonzero().flatten()
                    sparse[site] = {
                        "active_gate_ids": active.tolist(),
                        "values": encoded.continuous[site][j, active].tolist(),
                    }
                tagged.append(
                    {
                        **pos,
                        **{k: e[k] for k in ("group", "format", "cell", "suffix", "date")},
                        "pool": skip + i,
                        "support": sparse,
                    }
                )
            marked_rows.extend(tagged)
            plans.append(
                {
                    "pool": skip + i,
                    "examples": list(task.document_ids),
                    "task_anchors": list(task.anchor_ids),
                    "background_anchors": list(aligned.anchor_ids[task.anchor_count :]),
                }
            )
            graphs.extend(
                target_graphs(
                    backend, task, tagged, selected, members, importance, set(groups[:GRAPH_GROUPS])
                )
            )
            receivers.extend(
                measure_value_receivers(
                    backend, tagged, result, members, coords, examples, set(groups[:GRAPH_GROUPS])
                )
            )
            print("pool measured", i, len(tagged), len(graphs), len(receivers), flush=True)
        table = []
        for c in members:
            s = importance[c.matrix]
            u = backend.factors(c.model)[c.matrix][0][c.feature]
            table.append(
                {
                    "id": c.key,
                    "model": c.model,
                    "layer": c.matrix.layer,
                    "matrix": c.matrix.matrix,
                    "gate": c.gate.key,
                    "sigma": s.sigma,
                    "beta": float(s.beta[c.feature]),
                    "write_norm": float(u.norm()),
                }
            )
    finally:
        backend.close()
    e = np.concatenate(curve)
    r = abs(e) * np.asarray([c["write_norm"] / c["sigma"] for c in table])
    np.savez_compressed(
        args.output / "values.npz",
        coefficient=e,
        normalized=r,
        reference=np.concatenate(references),
        component_ids=np.asarray([c.key for c in members]),
        anchors=np.asarray([a["anchor_id"] for a in marked_rows]),
    )
    write_json(args.output / "components.json", table)
    write_json(args.output / "pools.json", plans)
    write_json(
        args.output / "coverage.json",
        {
            "missing_common_positions": missing,
            "anchors": len(marked_rows),
            "roles": dict(Counter(tag for a in marked_rows for tag in a["roles"])),
            "retained_targets": sum(len(xs) for a in graphs for xs in a["models"].values()),
        },
    )
    _write_jsonl(args.output / "anchors.jsonl", marked_rows)
    _write_jsonl(args.output / "taylor.jsonl", graphs)
    _write_jsonl(args.output / "value_receivers.jsonl", receivers)
    seal(
        args.output,
        {
            "dataset": DATASET,
            "split": args.split,
            "status": "measured",
            "preparedSha256": prep,
            "checkpointSha256": prep_manifest["checkpointSha256"],
            "nativeSha256": native_digests,
            "cohortSha256": cohort_sha,
            "components": [c.key for c in members],
            "backgroundSkip": skip,
            "poolCount": len(pools),
            "groups": groups,
            "sourceAspdSha256": sha256_file(Path(__file__)),
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_bytes": torch.cuda.max_memory_reserved(),
        },
        [
            "components.json",
            "pools.json",
            "coverage.json",
            "anchors.jsonl",
            "taylor.jsonl",
            "value_receivers.jsonl",
            "values.npz",
        ],
    )


if __name__ == "__main__":
    main()
