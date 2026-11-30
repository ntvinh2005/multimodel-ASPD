"""Replay early ASPD contributions through the month-state corridor."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aspd.multimodel.cli.discover_temporal_format_components import coefficients
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.evaluate_temporal_convergence import (
    DATASET,
    HEADS,
    capture,
    fraction,
)
from aspd.multimodel.cli.evaluate_temporal_format import hidden, jsonl, replace_hidden, seal, sealed
from aspd.multimodel.cli.measure_induction_query import _bundle_target, _measure
from aspd.multimodel.cli.measure_temporal_month_aspd import rank_by_matrix
from aspd.multimodel.cli.prepare_aspd_v3_induction import _write_jsonl
from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.cli.summarize_temporal_month import independent_summary
from aspd.multimodel.posthoc.artifacts import sha256_file, write_json
from aspd.multimodel.posthoc.ids import SITES, ComponentId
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
from aspd.multimodel.v3.temporal_receiver_paths import replay_receiver_layer

NOMINATIONS_PER_FORMAT = 2
MIN_ACTIVE_DISCOVERY = 3
GRAPH_CASES_PER_MODEL = 4


def verified(row, tokenizers, *, dataset=DATASET):
    aligned = align_canonical_text(
        row["prompt"],
        document_id=row["id"],
        source_group=dataset + "/" + row["split"],
        tokenizers=tokenizers,
        model_order=MODEL_ORDER,
        max_length=192,
    )
    result = _alignment_payload(aligned)
    month = next(a for a in result["anchors"] if a["anchor_id"] == row["anchors"]["month_end"])
    models = {}
    for model, d in aligned.tokenized.items():
        rec = row["models"][model]
        if (
            list(d.input_ids) != rec["ids"]
            or month["positions"][model]["token_index"] != rec["source"][-1]
        ):
            raise ValueError(
                "source-component replay changed the prepared native or canonical anchor"
            )
        models[model] = {"input_ids": d.input_ids, "attention_mask": d.attention_mask}
    return {
        "example": {
            "example_id": row["id"],
            "group_id": row["group"],
            "family": "month",
            "condition": row["role"],
            "split": row["split"],
            "prompt": row["prompt"],
        },
        "alignment": result,
        "models": models,
        "final_anchor_id": row["anchors"]["query"],
        "required_boundaries": list(row["boundaries"].values()),
    }


def lookup(rows):
    return {(r["group"], r["role"], r["format"], r["label"]): i for i, r in enumerate(rows)}


def candidates(rows, components, values, support):
    """Freeze separate per-format source nominations and active learned controls."""
    coords = lookup(rows)
    formats = defaultdict(set)
    for row in rows:
        if row["role"] == "date":
            formats[row["format"]].add(row["group"])
    output = []
    for model in MODEL_ORDER:
        columns = [i for i, c in enumerate(components) if c["model"] == model]
        for fmt, groups in sorted(formats.items()):
            contrasts = []
            date_rows = [
                i for i, r in enumerate(rows) if r["format"] == fmt and r["role"] == "date"
            ]
            active_count = Counter()
            for group in sorted(groups):
                a, b = sorted(
                    (i for i in date_rows if rows[i]["group"] == group),
                    key=lambda i: rows[i]["label"],
                )
                r = rows[a]
                code, field = [], []
                for j in (a, b):
                    xy = rows[j]["label"]
                    code.append(coords[group, "code", fmt, xy])
                    field.append(coords[group, "field", fmt, xy])
                diff = abs(values[a] - values[b])
                control = abs(values[code[0]] - values[code[1]])
                noise = (abs(values[a] - values[field[0]]) + abs(values[b] - values[field[1]])) / 2
                # Normalize across matrices before ranking. values have already
                # been divided by the archive scale and multiplied by write norm.
                contrasts.append(diff - (control + noise) / 2)
                active_count.update(int(i) for i in np.flatnonzero(support[a] | support[b]))
                if (r["role"], r["format"]) != ("date", fmt):
                    raise ValueError("component discovery matched incompatible cases")
            score = np.mean(contrasts, axis=0)
            approved = [
                i for i in columns if active_count[i] >= MIN_ACTIVE_DISCOVERY and score[i] > 0
            ]
            for anchor in sorted(approved, key=lambda i: (-float(score[i]), components[i]["id"]))[
                :NOMINATIONS_PER_FORMAT
            ]:
                ref = components[anchor]
                peers = [
                    i
                    for i in columns
                    if i != anchor and components[i]["matrix_key"] == ref["matrix_key"]
                ]

                def joint(i, date_rows=date_rows, anchor=anchor):
                    return len(
                        {
                            rows[j]["group"]
                            for j in date_rows
                            if support[j, i] and support[j, anchor]
                        }
                    )

                def fidelity(i, date_rows=date_rows, anchor=anchor):
                    differences = [
                        abs(abs(values[j, i]) - abs(values[j, anchor]))
                        for j in date_rows
                        if support[j, i] and support[j, anchor]
                    ]
                    return np.mean(differences) if differences else float("inf")

                eligible = [i for i in peers if joint(i) >= MIN_ACTIVE_DISCOVERY]
                control = (
                    min(eligible, key=lambda i: (-joint(i), fidelity(i), components[i]["id"]))
                    if eligible
                    else None
                )
                output.append(
                    {
                        "model": model,
                        "format": fmt,
                        "id": ref["id"],
                        "observational_effect": float(score[anchor]),
                        "active_discovery_groups": active_count[anchor],
                        "control": components[control]["id"] if control is not None else None,
                        "joint_discovery_groups": joint(control) if control is not None else 0,
                    }
                )
    return output


@torch.no_grad()
def component_corridor(model, rec, spec, target, head, factors, active, matching, device, seed):
    """Subtract a rank-one write, then clamp residual states outside the source span."""
    ids, src = rec["ids"], rec["source"]
    block = model.model.layers[target]
    layer = spec.matrix.layer
    module = model.get_submodule(spec.module_path)
    q = rec["positions"]["query"]
    mask = torch.ones(len(ids), dtype=torch.bool, device=device)
    mask[src] = False
    start, stop = spec.output_slice or (0, spec.d_out)
    points = {}

    class Reached(Exception):
        pass

    generator = torch.Generator(device=device).manual_seed(seed)

    def edit(_m, inputs, initial):
        if not isinstance(initial, torch.Tensor):
            raise ValueError("native matrix hook requires a tensor")
        clean = initial[:, src[-1], start:stop]
        if not torch.allclose(clean, clean[:1].expand_as(clean), atol=1e-6, rtol=1e-6):
            raise ValueError("clean rows differed before component intervention")
        x = inputs[0][0, src[-1]].float()
        u, v = factors
        e = x @ v
        amount = -e * u * active
        control = torch.zeros_like(amount)
        if matching is not None:
            cu, cv, ca = matching
            control = -(x @ cv) * cu * ca
        noise = torch.randn(amount.shape, device=device, generator=generator)
        norm = amount.norm()
        delta = torch.stack(
            (torch.zeros_like(amount), amount, 0.5 * amount, control, noise * norm / noise.norm())
        )
        y = initial.clone()
        y[1:, src[-1], start:stop] += delta
        if not torch.equal(y[:, mask], initial[:, mask]):
            raise ValueError("other source layer matrix writes changed")
        points.update(coefficient=float(e) * active, applied_l2=delta.norm(dim=-1).tolist())
        return y

    def clamp(_b, _inp, out):
        x = hidden(out).clone()
        x[1:, mask] = x[0, mask]
        if not torch.equal(x[:, mask], x[:1, mask].expand_as(x[:, mask])):
            raise ValueError("external token state changed under clamp")
        return replace_hidden(out, x)

    def end(_m, _in, out):
        raw = out.reshape(6, len(ids), -1, block.self_attn.head_dim)
        kv = head // (block.self_attn.config.num_attention_heads // raw.shape[-2])
        if not torch.allclose(
            raw[:, mask], raw[:1, mask].expand_as(raw[:, mask]), atol=1e-6, rtol=1e-5
        ):
            raise ValueError("late outside-source projection changed")
        points["values"] = raw[:, src, kv].cpu()
        raise Reached

    if max(src) >= q:
        raise ValueError("intervention does not precede query")
    with ExitStack() as hooks:
        hooks.callback(module.register_forward_hook(edit).remove)
        for j in range(layer, target):
            hooks.callback(model.model.layers[j].register_forward_hook(clamp).remove)
        hooks.callback(block.self_attn.v_proj.register_forward_hook(end).remove)
        try:
            model(
                input_ids=torch.tensor([ids], device=device).expand(6, -1).contiguous(),
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
        except Reached:
            pass
        else:
            raise ValueError("component replay did not reach the late projection")
    return points


def replay(backend, rows, plan):
    index = {r["id"]: r for r in rows}
    groups = lookup(rows)
    for key in MODEL_ORDER:
        model = backend.source_model(key)
        old_dtype = next(model.parameters()).dtype
        previous = model.config._attn_implementation
        model.float().config._attn_implementation = "eager"
        unit = SimpleNamespace(forward_model=model, text_backbone=model.model, key=key)
        layer, head = HEADS[key]
        spec = {h.matrix: h for h in backend.hook_specs(key)}
        factors = backend.factors(key)
        trace = {}
        try:
            for row in rows:
                if row["role"] == "date":
                    trace[row["id"]] = capture(
                        unit, row["models"][key], layer, head, backend.device
                    )[0]
            for entry in plan:
                if entry["model"] != key:
                    continue
                c = ComponentId.from_key(entry["id"])
                u, v = (x[c.feature].to(backend.device) for x in factors[c.matrix])
                peer = ComponentId.from_key(entry["control"]) if entry["control"] else None
                for row in rows:
                    if row["role"] != "date" or row["format"] != entry["format"]:
                        continue
                    h = trace[row["id"]]
                    foil = index[
                        rows[groups[row["group"], "date", row["format"], row["foil"]]]["id"]
                    ]
                    cf = trace[foil["id"]]
                    active = c.feature in row["support"][c.gate.site]["active_gate_ids"]
                    matching = None
                    cs = None
                    if peer is not None:
                        pu, pv = (x[peer.feature].to(backend.device) for x in factors[peer.matrix])
                        cs = peer.feature in row["support"][peer.gate.site]["active_gate_ids"]
                        matching = (pu, pv, cs)
                    raw = row["models"][key]
                    seed = int(hashlib.sha256(f"{row['id']}/{c.key}".encode()).hexdigest()[:12], 16)
                    edit = component_corridor(
                        model,
                        raw,
                        spec[c.matrix],
                        layer,
                        head,
                        (u, v),
                        active,
                        matching,
                        backend.device,
                        seed,
                    )
                    val = edit["values"][1:] - edit["values"][0]
                    deltas = val.transpose(1, 2) @ h["mass"]
                    intermediate_val = val[1].clone()
                    intermediate_val[-1] = 0
                    restore = intermediate_val.T @ h["mass"]
                    arms = (
                        "identity",
                        "remove",
                        "half",
                        "learned_control",
                        "norm_control",
                        "restore_last",
                    )
                    outputs = replay_receiver_layer(
                        unit,
                        raw["ids"],
                        layer,
                        head,
                        raw["positions"]["query"],
                        list(torch.cat((deltas, restore[None])).to(backend.device)),
                        device=backend.device,
                        use_deltas=True,
                    )
                    mlp = (
                        outputs["mlp_write_before"][1 : len(arms) + 1]
                        - outputs["mlp_write_before"][0]
                    ).cpu()
                    axis = (
                        cf["message"] * (h["mass"].sum() / cf["mass"].sum().clamp_min(1e-12))
                        - h["message"]
                    )
                    fp_floor = float((edit["values"][0] - h["value"]).abs().max())
                    if float(val[0].abs().max()) > 1e-5 or float(mlp[0].abs().max()) > 1e-5:
                        raise ValueError("identity replay exceeded the fixed noise floor")
                    for i, (arm, msg) in enumerate(zip(arms, [*deltas, restore], strict=True)):
                        yield {
                            "id": c.key,
                            "model": key,
                            "gate": c.gate.key,
                            "control": entry["control"],
                            "example": row["id"],
                            "group": row["group"],
                            "month": row["label"],
                            "format": row["format"],
                            "source_anchor": row["anchors"]["month_end"],
                            "query_anchor": row["anchors"]["query"],
                            "token": raw["source"][-1],
                            "source_token_id": raw["ids"][raw["source"][-1]],
                            "query": raw["positions"]["query"],
                            "pool": row["pool"],
                            "active": active,
                            "control_active": cs,
                            "e": edit["coefficient"],
                            "arm": arm,
                            "source_write_l2": edit["applied_l2"][i]
                            if i < 5
                            else edit["applied_l2"][1],
                            "v_change_l2": float(val[i].norm())
                            if i < 5
                            else float(intermediate_val.norm()),
                            "message_fraction": fraction(msg, axis),
                            "message_l2": float(msg.norm()),
                            "mlp_fraction": fraction(mlp[i], cf["mlp_write"] - h["mlp_write"]),
                            "capture_v_fp32_floor": fp_floor,
                        }
        finally:
            model.to(old_dtype).config._attn_implementation = previous


def causal_summary(rows):
    choices = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        choices[r["id"], r["format"]][r["group"], r["example"]][r["arm"]] = r
    for (component, fmt), witnesses in sorted(choices.items()):
        active = [r for r in witnesses.values() if r["remove"]["active"]]
        matched = [r for r in active if r["remove"]["control_active"]]
        measures = {}
        for field in ("message_l2", "message_fraction", "mlp_fraction"):
            measures[field] = {}
            for label, group in (
                ("all", list(witnesses.values())),
                ("active", active),
                ("matched", matched),
            ):
                records = []
                for r in group:
                    a = r["remove"][field]
                    b = r["learned_control" if label == "matched" else "norm_control"][field]
                    if a is not None and b is not None:
                        records.append((r["remove"]["group"], abs(a) - abs(b)))
                measures[field][label] = independent_summary(records)
        yield {
            "id": component,
            "format": fmt,
            "measures_absolute_minus_control": measures,
            "tested": len(witnesses),
            "active": len(active),
            "matched": len(matched),
            "noise_max": max(r["remove"]["capture_v_fp32_floor"] for r in witnesses.values()),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "previous", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--split", choices=("discovery", "heldout"), default="discovery")
    a = p.parse_args()
    start = time.monotonic()
    _, ref = read_contract(a.config)
    prep, prep_sha = sealed(a.prepared)
    old, old_sha = sealed(a.previous)
    if (
        prep["dataset"] != DATASET
        or prep["checkpointSha256"] != old["checkpointSha256"]
        or prep["checkpointSha256"] != ref["checkpoint_manifest_sha256"]
    ):
        raise ValueError("incompatible prepared and component cohort")
    _, tokenizers = load_tokenizer_contract(ref)
    groups = defaultdict(list)
    cases = {
        r["id"]: r
        for r in jsonl(a.prepared / f"{a.split}.jsonl")
        if r["role"] in ("date", "field", "code", "day_number")
    }
    for r in cases.values():
        groups[r["group"]].append(verified(r, tokenizers))
    pools = pack_groups(list(groups.values()), ref["batch_topk"]["task_anchor_budget_per_pool"])
    items = set(map(ComponentId.from_key, old["components"]))
    skip = 4
    graph_counts = Counter()
    plan_sha = None
    if a.split == "heldout":
        d, plan_sha = sealed(a.plan)
        if d["preparedSha256"] != prep_sha or d["split"] != "discovery":
            raise ValueError("confirmation requires frozen component plan")
        items = set(map(ComponentId.from_key, d["components"]))
        nominations = json.loads((a.plan / "plan.json").read_text())
        skip = d["first_background_pool"] + d["pool_count"]
    catalog, reps = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    a.output.mkdir(exist_ok=False)
    backend = V31CheckpointBackend(backend_options(ref), work_dir=a.output / "stream_state")
    rows, curves, refs, plans, graphs = [], [], [], [], []
    try:
        for k, (chunk, bg) in enumerate(
            zip(pools, backend.aligned_pools(len(pools), skip=skip), strict=True)
        ):
            task = task_pool_from_verified(chunk, mechanism=DATASET)
            merged = merge_task_and_background(task, bg, pool_anchors=2048)
            enc = backend.encode_aligned_pool(merged, capture_preprojection=True)
            support = {s: enc.pool.gates[s][: task.anchor_count].cpu() for s in SITES}
            anchors = {x: i for i, x in enumerate(task.anchor_ids)}
            indices = [anchors[cases[x]["anchors"]["month_end"]] for x in task.document_ids]
            if any(int(enc.pool.gates[s].sum()) != 2048 * 32 for s in SITES):
                raise ValueError("calibration must retain natural BatchTopK")
            if k == 0 and a.split == "discovery":
                items.update(rank_by_matrix(support, indices, reps, catalog))
            members = sorted(items)
            curves.append(coefficients(backend, task, support, members)[indices])
            refs.append(enc.preprojection_reference[indices].cpu().float().numpy())
            for ident, i in zip(task.document_ids, indices, strict=True):
                sparse = {}
                for site in SITES:
                    ix = support[site][i].nonzero().flatten()
                    sparse[site] = {
                        "active_gate_ids": ix.tolist(),
                        "values": enc.continuous[site][i, ix].tolist(),
                    }
                row = {**cases[ident], "support": sparse, "pool": k + skip}
                rows.append(row)
                if a.split == "heldout" and row["role"] == "date":
                    selected = defaultdict(tuple)
                    chosen = set()
                    for entry in nominations:
                        c = ComponentId.from_key(entry["id"])
                        if (
                            entry["format"] == row["format"]
                            and graph_counts[c.model] < GRAPH_CASES_PER_MODEL
                            and (c.feature in sparse[c.gate.site]["active_gate_ids"])
                        ):
                            selected[c.gate, c.model] += (c,)
                            chosen.add(c)
                    if chosen:
                        key = row["anchors"]["month_end"]
                        result, norms = _measure(
                            backend,
                            subset_pool(task, [i]),
                            [{"anchor_id": key, **sparse}],
                            {key: {c.gate for c in chosen}},
                            selected,
                            catalog,
                        )
                        for c in sorted(chosen):
                            graphs.append(
                                {
                                    "example": ident,
                                    "model": c.model,
                                    "anchor": key,
                                    "pool": k + skip,
                                    "target": _bundle_target(c, result[key][c], norms[c], catalog),
                                }
                            )
                        graph_counts.update({c.model for c in chosen})
            plans.append(
                {
                    "pool": k + skip,
                    "task_anchors": task.anchor_ids,
                    "background_anchors": merged.anchor_ids[task.anchor_count :],
                }
            )
            print("component pool", k, len(rows), flush=True)
        values = np.concatenate(curves)
        descriptors = []
        for c in members:
            u = backend.factors(c.model)[c.matrix][0][c.feature]
            scale = catalog[c.matrix].sigma
            descriptors.append(
                {
                    "id": c.key,
                    "model": c.model,
                    "matrix_key": c.matrix.key,
                    "bank": c.gate.site,
                    "feature": c.feature,
                    "layer": c.matrix.layer,
                    "matrix": c.matrix.matrix,
                    "scale": scale,
                    "write_norm": float(u.norm()),
                    "beta": float(catalog[c.matrix].beta[c.feature]),
                }
            )
        normalized = values * np.asarray([c["write_norm"] / c["scale"] for c in descriptors])
        gates = np.asarray(
            [
                [c.feature in set(row["support"][c.gate.site]["active_gate_ids"]) for c in members]
                for row in rows
            ]
        )
        if a.split == "discovery":
            nominations = candidates(rows, descriptors, normalized, gates)
        observations = list(replay(backend, rows, nominations))
    finally:
        backend.close()
    _write_jsonl(a.output / "components.jsonl", descriptors)
    _write_jsonl(a.output / "cases.jsonl", rows)
    _write_jsonl(a.output / "interventions.jsonl", observations)
    _write_jsonl(a.output / "taylor.jsonl", graphs)
    write_json(a.output / "summary.json", list(causal_summary(observations)))
    write_json(a.output / "plan.json", nominations)
    write_json(a.output / "pools.json", plans)
    np.savez_compressed(
        a.output / "observations.npz",
        normalized=normalized,
        coefficient=values,
        binary=gates,
        reference=np.concatenate(refs),
        anchors=np.asarray([r["anchors"]["month_end"] for r in rows]),
    )
    seal(
        a.output,
        {
            "preparedSha256": prep_sha,
            "sourceCohortSha256": old_sha,
            "cohortPlanSha256": plan_sha,
            "split": a.split,
            "components": [c.key for c in members],
            "checkpointSha256": prep["checkpointSha256"],
            "pool_count": len(pools),
            "first_background_pool": skip,
            "seconds": time.monotonic() - start,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "driverSha256": sha256_file(Path(__file__)),
        },
        [
            "components.jsonl",
            "cases.jsonl",
            "interventions.jsonl",
            "taylor.jsonl",
            "summary.json",
            "plan.json",
            "pools.json",
            "observations.npz",
        ],
    )


if __name__ == "__main__":
    main()
