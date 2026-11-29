"""Collect Experiment B component observations from discovery-localized native positions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aspd.multimodel.cli.collect_aspd_semantic_contributions import gated_coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_format import jsonl, seal, sealed
from aspd.multimodel.cli.measure_induction_query import _bundle_target, _measure
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId, GateId
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import (
    MODEL_ORDER,
    _alignment_payload,
    merge_task_and_background,
    subset_pool,
    task_pool_from_verified,
)
from aspd.multimodel.v3.negation import pack_groups
from aspd.multimodel.v3.temporal_format import DATASET, FIELDS, SPLITS, paired_ci


def localizations(plan, patch_summaries):
    """Keep discovery sites with paired transfer evidence in both directions."""
    samples = {(r["model"], r["field"], r["direction"], r["arm"]): r for r in patch_summaries}
    accepted, rejected = [], []
    for loc in plan:
        reasons = []
        for fmt in ("day_first", "iso"):
            for arm in ("cross_format_different_date", "cross_minus_matched_norm", "cross_minus_cross_format_same_date"):
                statistic = samples.get((loc["model"], loc["field"], fmt, arm), {}).get("margin_gain", {})
                interval = statistic.get("ci95")
                if statistic.get("n") != 20 or interval is None or interval[0] <= 0:
                    reasons.append(f"{fmt}/{arm}")
        if reasons:
            rejected.append({**loc, "not_qualified": reasons})
        else:
            accepted.append(loc)
    return accepted, rejected


def aligned_verified(row, tokenizers, maximum):
    result = align_canonical_text(
        row["prompt"], document_id=row["id"], source_group=f"{DATASET}/{row['split']}",
        tokenizers=tokenizers, model_order=MODEL_ORDER, max_length=maximum,
    )
    alignment = _alignment_payload(result)
    boundaries = {a["character_boundary"]: a for a in alignment["anchors"]}
    if ({role: boundaries[point]["anchor_id"] for role, point in row["boundaries"].items() if point in boundaries}
            != row["anchors"]):
        raise ValueError("ASPD alignment differs from the native Experiment B anchor")
    example = {"example_id": row["id"], "group_id": row["group"], "family": "format", "condition": row["cell"],
               "split": row["split"], "prompt": row["prompt"]}
    models = {}
    for key, document in result.tokenized.items():
        if list(document.input_ids) != row["models"][key]["ids"]:
            raise ValueError("native tokenizer changed after preparation")
        models[key] = {"input_ids": document.input_ids, "attention_mask": document.attention_mask}
    return {"example": example, "alignment": alignment, "models": models,
            "final_anchor_id": row["anchors"]["query"], "required_boundaries": list(row["boundaries"].values())}


def choose_representatives(positions, gates, reps, importance, locations):
    """Use the prior Temporal 8-gate-per-site calibration and archive representatives."""
    components = set()
    for location in locations:
        model, field, layer, point = (location[k] for k in ("model", "field", "layer", "point"))
        rows = [i for i, p in enumerate(positions) if (p["field"], p["point"]) == (field, point)]
        if not rows:
            raise ValueError(f"calibration pool lacks localized field and point {field}/{point}")
        for site in SITES:
            active = gates[site][rows].sum(dim=0)
            archive = importance.gate_fire_counts(site).float().cpu()
            ranks = active.float().cpu() / (archive + 1).sqrt()
            eligible = []
            for i in torch.nonzero(active >= 2).flatten().tolist():
                region = [c for c in reps.get((GateId(site, i), model), ()) if c.matrix.layer <= layer]
                if region:
                    eligible.append((float(ranks[i]), i, region))
            for _, _, members in sorted(eligible, key=lambda x: (-x[0], x[1]))[:8]:
                components.update(members)
    return sorted(components)


def coefficients(backend, task, support, members):
    by_model = defaultdict(list)
    for column, c in enumerate(members):
        by_model[c.model].append((column, c))
    values = np.full((task.anchor_count, len(members)), np.nan, dtype=np.float32)
    model_inputs = backend._model_inputs(task)
    for model, entries in by_model.items():
        inputs = model_inputs[model]
        factors = backend.factors(model)
        matrices = defaultdict(list)
        for column, c in entries:
            matrices[c.matrix].append((column, c.feature))
        hooks = [spec for spec in backend.hook_specs(model) if spec.matrix in matrices]
        for start in range(0, len(task.document_ids), 12):
            indices = torch.nonzero((inputs.anchor_document >= start) & (inputs.anchor_document < start + 12))
            rows = indices.flatten().tolist()
            if not rows:
                continue
            batch = inputs.subset(rows).to(backend.device)
            captured = capture_matrix_io(backend.source_model(model), batch, hooks)
            for matrix, (x, _) in captured.items():
                columns, features = zip(*matrices[matrix], strict=True)
                values[np.ix_(rows, columns)] = gated_coefficients(
                    x, factors[matrix][1][list(features)], support[matrix.site][rows][:, features].to(backend.device),
                ).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("component coefficient capture was incomplete")
    return values


def profiles(positions, magnitudes, member_ids, locations, resamples):
    values = defaultdict(dict)
    for position, strengths in zip(positions, magnitudes, strict=True):
        values[position["group"], position["field"], position["point"], position["suffix"]][position["cell"]] = strengths
    out = []
    for location in locations:
        model, field, layer, point = (location[k] for k in ("model", "field", "layer", "point"))
        indices = [i for i, c in enumerate(member_ids) if c.model == model and c.matrix.layer <= layer]
        groups = defaultdict(list)
        for (group, group_field, role, _), cells in values.items():
            if role != point or group_field != field or set(cells) != set("ABCD"):
                continue
            a, b, c, d = (cells[k][indices] for k in "ABCD")
            baseline = (abs(a - d) + abs(b - c))/2
            groups[group].append(np.stack((baseline - (abs(a-b) + abs(c-d))/2,
                                           baseline - (abs(a-c) + abs(b-d))/2)))
        vectors = np.stack([np.mean(rows, axis=0) for rows in groups.values()]) if groups else np.empty((0, 2, len(indices)))
        for n, index in enumerate(indices):
            out.append({**location, "component": member_ids[index].key,
                        "semantic": paired_ci(vectors[:, 0, n], resamples=resamples),
                        "format": paired_ci(vectors[:, 1, n], resamples=resamples)})
    return out


def measure_graphs(backend, task, positions, selected, member_ids, gates, locs, importance, groups_per_field):
    """Measure existing signed Taylor edges at selected complete paired anchors."""
    locations = {(v["model"], v["field"], v["point"]): v["layer"] for v in locs}
    for position, index in zip(positions, selected, strict=True):
        if int(position["group"].rsplit("/", 1)[-1]) % 20 >= groups_per_field:
            continue
        by_model = {}
        reps = defaultdict(tuple)
        for model in MODEL_ORDER:
            layer = locations.get((model, position["field"], position["point"]))
            if layer is None:
                continue
            ranked = sorted(
                ((-float(importance[c.matrix].beta[c.feature]), c) for c in member_ids
                 if c.model == model and c.matrix.layer <= layer and bool(gates[c.gate.site][index, c.feature])),
            )
            by_model[model] = [c for _, c in ranked[:8]]
            for c in by_model[model]:
                reps[c.gate, model] += (c,)
        anchor = position["anchor"]
        if not reps:
            yield {**position, "models": {m: [] for m in by_model}, "status": "no_active_targets"}
            continue
        request = {"anchor_id": anchor, **{site: position["support"][site] for site in SITES}}
        requested = {anchor: {g for g, _ in reps}}
        measured, norms = _measure(backend, subset_pool(task, [index]), [request], requested, reps, importance)
        yield {**position, "models": {
            model: [_bundle_target(c, measured[anchor][c], norms[c], importance) for c in members]
            for model, members in by_model.items()
        }, "status": "measured"}


def entry(args):
    spec, reference = read_contract(args.config)
    prepared, prep_sha = sealed(args.prepared)
    plans, rejected, patch_digests = [], [], {}
    for root in args.patch_discovery:
        patch, digest = sealed(root)
        if (patch.get("mode"), patch.get("split"), patch.get("smoke"), patch.get("preparedSha256")) != (
                "patch", "discovery", False, prep_sha):
            raise ValueError("component nominations require full discovery-only native patching")
        plan_path = args.plan_dir / (root.name.removesuffix("-patch-discovery") + "-discovery")
        plan, plan_sha = sealed(plan_path)
        if patch["planSha256"] != plan_sha:
            raise ValueError("native patching does not match its discovery localization plan")
        a, r = localizations(plan["locations"], json.loads((root / "summary.json").read_text()))
        plans.extend(a)
        rejected.extend(r)
        patch_digests[root.name] = digest
    args.output.mkdir(exist_ok=False)
    files = ["localizations.json"]
    write_json(args.output / files[0], {"accepted": plans, "rejected": rejected})
    meta = {"dataset": DATASET, "split": args.split, "preparedSha256": prep_sha,
            "checkpointSha256": prepared["checkpointSha256"], "patchDiscoverySha256": patch_digests}
    if not plans:
        seal(args.output, {**meta, "status": "no_qualifying_discovery_localization"}, files)
        return

    if args.split == "heldout":
        cohort, _ = sealed(args.cohort)
        if (cohort["patchDiscoverySha256"] != patch_digests or cohort["preparedSha256"] != prep_sha
                or cohort["graphGroupsPerField"] != args.graph_groups):
            raise ValueError("held-out component capture requires the exact discovery cohort")
        members = [ComponentId.from_key(x) for x in cohort["components"]]
    else:
        members = None
    _, tokenizers = load_tokenizer_contract(reference)
    examples = defaultdict(list)
    field_order = {k: i for i, k in enumerate(FIELDS)}
    roles = {field: {x["point"] for x in plans if x["field"] == field} for field in field_order}
    for row in jsonl(args.prepared / f"{args.split}.jsonl"):
        if roles[row["field"]] and row["suffix"] in (0, 1) and row["query"] == int(row["group"].rsplit("/", 1)[-1]) % 2:
            examples[row["group"]].append(row)
    ordered = sorted(examples.values(), key=lambda group: (int(group[0]["group"].rsplit("/", 1)[-1]) % 20,
                                                            field_order[group[0]["field"]]))
    records = {row["id"]: row for group in ordered for row in group}
    groups = [[aligned_verified(row, tokenizers, spec["max_sequence_tokens"]) for row in group] for group in ordered]
    pools = pack_groups(groups, reference["batch_topk"]["task_anchor_budget_per_pool"])
    importance, reps = _load_references(Path(reference["components"]["reference_posthoc_root"]))
    backend = V31CheckpointBackend(backend_options(reference), work_dir=args.output / "stream_state")
    anchor_rows, blocks, references, pool_records, graphs = [], [], [], [], []
    table = None
    try:
        for i, (rows, background) in enumerate(zip(pools, backend.aligned_pools(len(pools), skip=args.background_skip), strict=True)):
            task = task_pool_from_verified(rows, mechanism=DATASET)
            aligned = merge_task_and_background(task, background, pool_anchors=2048)
            encoded = backend.encode_aligned_pool(aligned, capture_preprojection=True)
            support = {site: encoded.pool.gates[site][:task.anchor_count].cpu() for site in SITES}
            if any(not torch.equal(encoded.pool.gates[site], encoded.continuous[site] > 0)
                   or int(encoded.pool.gates[site].sum()) != 2048*32 for site in SITES):
                raise ValueError("natural BatchTopK support changed")
            selected, positions = [], []
            anchor_index = {key: n for n, key in enumerate(task.anchor_ids)}
            for document_id in task.document_ids:
                row = records[document_id]
                for point in sorted(roles[row["field"]]):
                    if point in row["anchors"]:
                        anchor = row["anchors"][point]
                        loc = anchor_index[anchor]
                        selected.append(loc)
                        positions.append({k: row[k] for k in ("id", "group", "field", "cell", "suffix", "format")}
                                         | {"pool": i, "anchor": anchor, "point": point})
            if members is None:
                members = choose_representatives(positions, {site: support[site][selected] for site in SITES},
                                                 reps, importance, plans)
                if not members:
                    raise ValueError("no archived representatives at or before the localized layers")
            if table is None:
                table = []
                for c in members:
                    stats = importance[c.matrix]
                    norm = float(backend.factors(c.model)[c.matrix][0][c.feature].float().norm())
                    table.append({"id": c.key, "model": c.model, "layer": c.matrix.layer, "matrix": c.matrix.matrix,
                                  "gate": c.gate.key, "sigma": stats.sigma, "beta": float(stats.beta[c.feature]),
                                  "write_norm": norm})
                if any(not np.isfinite(c["sigma"]) or c["sigma"] <= 0 or not np.isfinite(c["write_norm"]) for c in table):
                    raise ValueError("invalid native normalization")
            coeffs = coefficients(backend, task, support, members)[selected]
            blocks.append(coeffs)
            references.append(encoded.preprojection_reference[selected].float().cpu().numpy())
            out_rows = []
            for p, loc in zip(positions, selected, strict=True):
                sparse = {}
                for site in SITES:
                    active = support[site][loc].nonzero().flatten()
                    sparse[site] = {"active_gate_ids": active.tolist(),
                                    "values": encoded.continuous[site][loc, active].tolist()}
                out_rows.append({**p, "support": sparse})
            anchor_rows.extend(out_rows)
            if args.graph_groups:
                graphs.extend(measure_graphs(backend, task, out_rows, selected, members, support,
                                             plans, importance, args.graph_groups))
            pool_records.append({"index": i, "task_anchors": list(task.anchor_ids),
                                 "background_anchors": list(aligned.anchor_ids[task.anchor_count:])})
        assert members is not None
        assert table is not None
    finally:
        backend.close()
    values = np.concatenate(blocks)
    norm = np.asarray([c["write_norm"] / c["sigma"] for c in table])
    strength = np.abs(values) * norm
    write_json(args.output / "components.json", table)
    write_json(args.output / "pools.json", pool_records)
    _write_jsonl(args.output / "anchors.jsonl", anchor_rows)
    np.savez_compressed(args.output / "values.npz", coefficient=values, normalized=strength,
                        reference=np.concatenate(references), component_ids=np.asarray([c.key for c in members]),
                        anchors=np.asarray([p["anchor"] for p in anchor_rows]))
    write_json(args.output / "profiles.json", profiles(anchor_rows, strength, members, plans, spec["bootstrap_resamples"]))
    _write_jsonl(args.output / "taylor.jsonl", graphs)
    files += ["components.json", "pools.json", "anchors.jsonl", "values.npz", "profiles.json", "taylor.jsonl"]
    seal(args.output, {**meta, "status": "measured", "backgroundSkip": args.background_skip,
                       "graphGroupsPerField": args.graph_groups,
                       "components": [c.key for c in members], "sourceComponentSha256": sha256_file(Path(__file__))}, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "prepared", "output", "plan_dir"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--patch-discovery", type=Path, nargs="+", required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--background-skip", type=int, required=True)
    parser.add_argument("--graph-groups", type=int, default=0)
    args = parser.parse_args()
    if (args.split == "heldout") != bool(args.cohort):
        parser.error("only held-out passes a sealed discovery component cohort")
    if args.background_skip < 0 or not 0 <= args.graph_groups <= 20:
        parser.error("invalid background offset or graph group limit")
    entry(args)


if __name__ == "__main__":
    main()
