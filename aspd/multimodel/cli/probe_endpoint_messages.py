"""Bounded C follow-up to isolate native first-position messages into two O receivers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, read, sealed, verified
from aspd.multimodel.cli.cache_interval_background import read_cached
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.measure_endpoint_binding import Pool, component, describe, native
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.endpoint_binding import (
    coefficient_change,
    replay_mlp_receivers,
    replay_receiver_input,
)
from aspd.multimodel.posthoc.interval_isolation import RankOne, capture_value_to_output
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.endpoint_binding import BACKGROUND, DATASET, DOMAINS
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified
from aspd.multimodel.v3.temporal_aspd_receiver_paths import replay_output_component

MODELS = {"gemma": 16, "smol": 8}
RECIPIENTS = {
    "reference": ("first_changed", "second_changed", "translated", "between", "product_ids"),
    "multi_reference": ("multi_swapped_first",),
    "product_ids": (),
}


def zero_projector(v_x, v_write):
    return RankOne(torch.zeros_like(v_x.float()), v_write.float(), True)


def project_reference(pool, model, rows, target_component, spec):
    packed = pool.backend._model_inputs(task_pool_from_verified(rows, mechanism=DATASET))[model]
    task = task_pool_from_verified(rows, mechanism=DATASET)
    by_anchor = {a: i for i, a in enumerate(task.anchor_ids)}
    anchor_ids = [row["endpoints"][model]["second_endpoint"]["anchor"] for row in rows]
    prepared = packed.subset([by_anchor[a] for a in anchor_ids]).to(pool.backend.device)
    captures = capture_matrix_io(pool.backend.source_model(model), prepared, [spec])[spec.matrix]
    return {
        row["example"]["example_id"]: float(
            pool.factor(target_component, row, "second_endpoint").coefficient(captures[0][i])
        )
        for i, row in enumerate(rows)
    }


def build_case(pool, model, domain, condition, group, v_component, o, vs, ospec, batch_reference):
    backend = pool.backend
    net = backend.source_model(model)
    row = group[domain, condition]
    source_role = "first_endpoint"
    receiver_role = "second_endpoint"
    endpoint = row["endpoints"][model]
    src = endpoint[source_role]
    dst = endpoint[receiver_role]
    case = row["example"]
    inp = native(backend, row, model, receiver_role)
    clean_mlp, act, _, ids, paths = pool.local(model, row)
    gate, up, down = [pool.factor(c, row, receiver_role) for c in ids]
    o_factor = pool.factor(o, row, receiver_role)

    def read_v(sample, role):
        captures = capture_matrix_io(net, native(backend, sample, model, role), [vs])
        linear_in, out = captures[vs.matrix]
        return linear_in[0], out[0]

    x_v, y_v = read_v(row, source_role)
    proxy = zero_projector(x_v, y_v)
    args = (net, inp, vs, ospec, src["position"], dst["position"])
    clean_native = capture_value_to_output(*args, proxy, 0, None)["o_x"]
    if not torch.equal(clean_native, capture_value_to_output(*args, proxy, 0, None)["o_x"]):
        raise ValueError("Native O baseline repeated with a different result")
    clean_o = float(o_factor.coefficient(clean_native))
    floor_o = abs(clean_o - batch_reference[case["example_id"]]) * pool.scale(o, o_factor)
    layer = o.matrix.layer
    zero = replay_receiver_input(
        net, inp, ospec.module_path, paths[1], torch.zeros_like(o_factor.write)
    )
    if not torch.equal(zero.mlp_input, clean_mlp.native_input):
        raise ValueError("Native receiver and clean MLP captures differ")
    batch = replay_output_component(
        net,
        row["models"][model]["input_ids"],
        layer,
        dst["position"],
        torch.zeros_like(o_factor.write)[None],
        device=backend.device,
    )
    floor_down = abs(
        float(coefficient_change(down, clean_mlp.hidden, batch["mlp_down"][0]))
    ) * pool.scale(ids[-1], down)

    def changed(source, write):
        send = zero_projector(x_v, write)
        patched = capture_value_to_output(
            net, inp, vs, ospec, source["position"], dst["position"], send, 1, 1.0
        )
        return float(coefficient_change(o_factor, clean_native, patched["o_x"]))

    def downstream(delta):
        trace = replay_receiver_input(net, inp, ospec.module_path, paths[1], delta * o_factor.write)
        effects = replay_mlp_receivers(clean_mlp, trace.mlp_input, act, up, down, gate)
        rest = replay_mlp_receivers(
            clean_mlp, trace.mlp_input, act, up, down, gate, restore_up=True
        )
        return {
            "applied_O_write_norm": float(
                (trace.attention_write.double() - zero.attention_write.double()).norm()
            ),
            "up": describe(ids[1], effects["up"], up, pool),
            "down": describe(ids[2], effects["down"], down, pool),
            "down_after_restoring_up": describe(ids[2], rest["down"], down, pool),
        }

    gen = torch.Generator(device=backend.device).manual_seed(
        int(hashlib.sha256(f"{case['example_id']}/{model}".encode()).hexdigest()[:12], 16)
    )
    direction = torch.randn(y_v.shape, generator=gen, device=backend.device)
    direction /= direction.norm()
    arms = []

    def append(label, kind, source, replacement, donor=None):
        delta = changed(source, replacement)
        control_delta = changed(source, direction * replacement.float().norm())
        if replacement.count_nonzero() == 0 and (delta != 0 or control_delta != 0):
            raise ValueError("A zero write perturbed the native O coefficient")
        donor_anchor = donor["endpoints"][model][source_role]["anchor"] if donor else None
        donor_expected = None
        donor_matches = None
        if donor is not None:
            d = donor["endpoints"][model][receiver_role]
            donor_matches = (d["position"], d["token_ids"]) == (dst["position"], dst["token_ids"])
            donor_expected = batch_reference[donor["example"]["example_id"]] - clean_o
        arms.append(
            {
                "arm": label,
                "kind": kind,
                "source": source,
                "receiver": dst,
                "donor_anchor": donor_anchor,
                "donor_receiver_tokens_and_position_match": donor_matches,
                "donor_O_difference": donor_expected,
                "source_patch_norm": float(replacement.double().norm()),
                "O_delta": delta,
                "normalized_O_delta": abs(delta) * pool.scale(o, o_factor),
                "control_O_delta": control_delta,
                "control_normalized_O_delta": abs(control_delta) * pool.scale(o, o_factor),
                "downstream": downstream(delta),
                "matched_source_norm_downstream": downstream(control_delta),
            }
        )

    append("zero", "full_native_source_message", src, torch.zeros_like(y_v))
    append("remove_first", "full_native_source_message", src, -y_v)
    if condition == "multi_reference":
        ds = endpoint["other_first"]
        append(
            "remove_distractor", "full_native_source_message", ds, -read_v(row, "other_first")[1]
        )
    for name in RECIPIENTS[condition]:
        donor = group[domain, name]
        y_donor = read_v(donor, source_role)[1]
        append(name, "full_native_source_message", src, y_donor.float() - y_v.float(), donor)
        if model == "smol" and name in ("first_changed", "multi_swapped_first"):
            a = pool.factor(v_component, row, source_role)
            b = pool.factor(v_component, donor, source_role)
            if a.active and b.active:
                donor_x = read_v(donor, source_role)[0]
                dv = (b.coefficient(donor_x) - a.coefficient(x_v)) * a.write
                append(name, "SmolLM2_L08_V_PRE_2735", src, dv, donor)
    restoration = downstream(0)
    if restoration["down"]["delta"] != 0 or restoration["up"]["delta"] != 0:
        raise ValueError("Restore-O arm did not reproduce the native baseline")
    return {
        "model": model,
        "family": case["group_id"],
        "example": case["example_id"],
        "prompt": case["prompt"],
        "domain": domain,
        "condition": condition,
        "source": src,
        "receiver": dst,
        "O_component": o.key,
        "O_bank": o.gate.site,
        "O_active": o_factor.active,
        "down_active": down.active,
        "O_clean_e": clean_o,
        "O_backend_disagreement": floor_o,
        "down_backend_disagreement": floor_down,
        "direct_O_removal": downstream(-clean_o),
        "restore_O": restoration,
        "arms": arms,
    }


def run(args):
    if os.environ.get("EXPERIMENT_C_BINDING_GPU_AUTHORIZED") != "1" or not os.environ.get(
        "SLURM_JOB_ID"
    ):
        raise ValueError("A separately authorized Slurm allocation is required")
    config, ref = read_contract(args.config)
    prep = sealed(args.prepared, "PREPARED")
    cache = sealed(args.background, "COMPLETE")
    if (config["experiment_id"], prep["dataset"], prep["checkpointSha256"]) != (
        DATASET,
        DATASET,
        CHECKPOINT,
    ):
        raise ValueError("Unexpected Experiment C contract")
    if prep["configSha256"] != sha256_file(args.config) or prep["backgroundSha256"] != sha256_file(
        args.background / "manifest.json"
    ):
        raise ValueError("Manipulated contract or background set")
    groups = read(verified(args.prepared, prep, "pools.json"))["discovery"]
    if [g["background"] for g in groups] != list(BACKGROUND["discovery"]):
        raise ValueError("Discovery pool coordinates changed")
    with verified(args.prepared, prep, "discovery.jsonl").open() as stream:
        known = {r["example"]["example_id"]: r for r in map(json.loads, stream)}
    start = time.monotonic()
    args.output.mkdir()
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "backend")
    importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    files = []
    try:
        for i, g in enumerate(groups):
            rows = [known[k] for k in g["examples"]]
            group = {
                (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r
                for r in rows
            }
            natural = read_cached(args.background, cache, g["background"])
            task = task_pool_from_verified(rows, mechanism=DATASET)
            joined = merge_task_and_background(task, natural, pool_anchors=2048)
            pool = Pool(backend, rows, joined, importance)
            result = []
            for model, layer in MODELS.items():
                vm = component(model, layer, "v", 2735)
                om = component(model, layer, "o")
                vs, ospec = (pool.specs[model][c.matrix] for c in (vm, om))
                batch_reference = project_reference(pool, model, rows, om, ospec)
                for domain in DOMAINS:
                    for condition in RECIPIENTS:
                        result.append(
                            build_case(
                                pool,
                                model,
                                domain,
                                condition,
                                group,
                                vm,
                                om,
                                vs,
                                ospec,
                                batch_reference,
                            )
                        )
            name = f"family-{i:02d}-native-message.json"
            write_json(args.output / name, result)
            files.append(name)
            print(f"Completed focused family {i + 1}/{len(groups)}", flush=True)
        manifest = {
            "dataset": DATASET,
            "split": "discovery",
            "families": len(groups),
            "checkpointSha256": CHECKPOINT,
            "preparationSha256": sha256_file(args.prepared / "manifest.json"),
            "backgroundSha256": sha256_file(args.background / "manifest.json"),
            "sourceSha256": sha256_file(Path(__file__)),
            "elapsedSeconds": time.monotonic() - start,
            "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
            "runtime": runtime_provenance(),
            "artifacts": {n: sha256_file(args.output / n) for n in files},
        }
        write_json(args.output / "manifest.json", manifest)
        (args.output / "COMPLETE").write_text(sha256_file(args.output / "manifest.json") + "\n")
    finally:
        backend.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "prepared", "background", "output"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
