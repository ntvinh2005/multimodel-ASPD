"""Discovery-only Experiment C endpoint-message replay and restoration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

from aspd.multimodel.cli.audit_interval_archive import CHECKPOINT, read, sealed, verified
from aspd.multimodel.cli.cache_interval_background import read_cached
from aspd.multimodel.cli.evaluate_aspd_v3_induction import _load_references
from aspd.multimodel.cli.evaluate_aspd_v3_negation import backend_options
from aspd.multimodel.cli.prepare_aspd_v3_negation import read_contract
from aspd.multimodel.posthoc.artifacts import runtime_provenance, sha256_file, write_json
from aspd.multimodel.posthoc.backend import ModelInputs
from aspd.multimodel.posthoc.endpoint_binding import (
    coefficient_change,
    replay_mlp_receivers,
    replay_receiver_input,
)
from aspd.multimodel.posthoc.ids import ComponentId, MatrixId
from aspd.multimodel.posthoc.interval_isolation import (
    RankOne,
    capture_mlp,
    capture_value_to_output,
    replay_mlp_edge,
)
from aspd.multimodel.posthoc.source_hooks import capture_matrix_io
from aspd.multimodel.posthoc.v31_backend import V31CheckpointBackend
from aspd.multimodel.v3.endpoint_binding import BACKGROUND, DATASET, DOMAINS
from aspd.multimodel.v3.induction import merge_task_and_background, task_pool_from_verified
from aspd.multimodel.v3.temporal_aspd_receiver_paths import replay_output_component

LOCAL = {"gemma": 16, "smol": 8, "granite": 18}
ATTENTION = {"smol": (8, 8147), "granite": (22, 321)}
SEED = {"gemma": (16, "mlp_gate"), "smol": (8, "mlp_up"), "granite": (17, "mlp_gate")}
DONORS = ("first_changed", "second_changed", "translated", "between", "product_ids")
STRENGTHS = (0.0, 0.25, 0.5, 1.0)


def component(model, layer, matrix, feature=4089):
    return ComponentId(MatrixId(model, layer, matrix), feature)


def native(backend, row, model, role):
    d = row["models"][model]
    p = row["endpoints"][model][role]["position"]
    device = backend.device
    return ModelInputs(
        torch.tensor([d["input_ids"]], device=device),
        torch.tensor([d["attention_mask"]], device=device),
        torch.tensor([0], device=device),
        torch.tensor([p], device=device),
    )


def case_ids(model):
    local = LOCAL[model]
    layer, matrix = SEED[model]
    cases = [
        component(model, local, "mlp_up"),
        component(model, local, "mlp_gate"),
        component(model, local, "mlp_down"),
        component(model, layer, matrix, 4783),
        component(model, layer, "mlp_down"),
    ]
    if model in ATTENTION:
        layer, v = ATTENTION[model]
        cases.extend((component(model, layer, "v", v), component(model, layer, "o")))
    return tuple(dict.fromkeys(cases))


class Pool:
    def __init__(self, backend, rows, joined, importance):
        self.backend = backend
        self.importance = importance
        self.rows = rows
        encoded = backend.encode_aligned_pool(joined)
        self.indices = {a: i for i, a in enumerate(encoded.pool.anchor_ids)}
        self.binary, self.continuous = encoded.pool.gates, encoded.continuous
        self.specs = {m: {s.matrix: s for s in backend.hook_specs(m)} for m in LOCAL}

    def factor(self, c, row, role):
        u, v = self.backend.factors(c.model)[c.matrix]
        idx = self.indices[row["endpoints"][c.model][role]["anchor"]]
        g = bool(self.binary[c.gate.site][idx, c.feature])
        return RankOne(v[c.feature], u[c.feature], g)

    def scale(self, c, f):
        scale = float(f.write.double().norm()) / self.importance[c.matrix].sigma
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Nonpositive native normalization scale")
        return scale

    def readings(self, model):
        ids = case_ids(model)
        matrices = tuple(dict.fromkeys(c.matrix for c in ids))
        specs = [self.specs[model][m] for m in matrices]
        task = task_pool_from_verified(self.rows, mechanism=DATASET)
        packed = self.backend._model_inputs(task)[model]
        doc_by_id = {a: i for i, a in enumerate(task.anchor_ids)}
        cases = [(row, role) for row in self.rows for role in row["endpoints"][model]]
        indices = [doc_by_id[r["endpoints"][model][role]["anchor"]] for r, role in cases]
        result = {}
        for start in range(0, len(indices), 96):
            subset = indices[start : start + 96]
            io = capture_matrix_io(
                self.backend.source_model(model),
                packed.subset(subset).to(self.backend.device),
                specs,
            )
            for i, (row, role) in enumerate(cases[start : start + len(subset)]):
                endpoint = row["endpoints"][model][role]
                example = row["example"]
                for c in ids:
                    f = self.factor(c, row, role)
                    e = float(f.coefficient(io[c.matrix][0][i]))
                    idx = self.indices[endpoint["anchor"]]
                    result[example["example_id"], role, c.key] = {
                        "model": model,
                        "component": c.key,
                        "bank": c.gate.site,
                        "family": example["group_id"],
                        "example": example["example_id"],
                        **example["metadata"],
                        **endpoint,
                        "role": role,
                        "active": f.active,
                        "gate": float(self.continuous[c.gate.site][idx, c.feature]),
                        "e": e,
                        "normalized": abs(e) * self.scale(c, f),
                    }
        return result

    def local(self, model, row):
        layer = LOCAL[model]
        ids = [component(model, layer, name) for name in ("mlp_gate", "mlp_up", "mlp_down")]
        paths = [self.specs[model][c.matrix].module_path for c in ids]
        inputs = native(self.backend, row, model, "second_endpoint")
        return (*capture_mlp(self.backend.source_model(model), inputs, *paths), inputs, ids, paths)


def describe(c, pair, factor, pool):
    x, y = (float(t) for t in pair)
    change = y - x
    return {
        "component": c.key,
        "bank": c.gate.site,
        "active": factor.active,
        "clean_e": x,
        "edited_e": y,
        "delta": change,
        "normalized_delta": abs(change) * pool.scale(c, factor),
    }


def local_arms(pool, model, row, clean, activation, ids):
    _, up, down = ids
    source, target = (pool.factor(c, row, "second_endpoint") for c in (up, down))
    for strength in STRENGTHS:
        yield {
            "arm": "remove_up",
            "source": up.key,
            "target": down.key,
            **replay_mlp_edge(
                clean,
                activation,
                source,
                target,
                branch="mlp_up",
                strength=strength,
                sigma=pool.importance[down.matrix].sigma,
            ),
        }
    # Discovery measures support and magnitude of physically matched alternatives;
    # identities for confirmation are selected and sealed after discovery.
    i = pool.indices[row["endpoints"][model]["second_endpoint"]["anchor"]]
    for feature in pool.binary["mid"][i].nonzero(as_tuple=True)[0].tolist():
        if feature == up.feature:
            continue
        control = component(model, up.matrix.layer, "mlp_up", feature)
        other = pool.factor(control, row, "second_endpoint")
        w = float(other.coefficient(clean.native_input).abs()) * pool.scale(control, other)
        if w == 0:
            continue
        yield {
            "arm": "active_up_control_inventory",
            "source": control.key,
            "target": down.key,
            "source_magnitude": w,
            **replay_mlp_edge(
                clean,
                activation,
                other,
                target,
                branch="mlp_up",
                strength=1.0,
                sigma=pool.importance[down.matrix].sigma,
            ),
        }


def attention_case(pool, model, row, group, profile, clean_bundle):
    layer, feature = ATTENTION[model]
    v, o = component(model, layer, "v", feature), component(model, layer, "o")
    net = pool.backend.source_model(model)
    vs, ospec = (pool.specs[model][c.matrix] for c in (v, o))
    recipient = row["endpoints"][model]
    target = recipient["second_endpoint"]
    earlier_role = "first_endpoint"
    if earlier_role not in recipient:
        return
    earlier = recipient[earlier_role]
    inputs = native(pool.backend, row, model, "second_endpoint")
    source, receiver = pool.factor(v, row, earlier_role), pool.factor(o, row, "second_endpoint")
    head_args = (net, inputs, vs, ospec, earlier["position"], target["position"], source)
    zero = capture_value_to_output(*head_args, 0.0, None)
    repeat = capture_value_to_output(*head_args, 0.0, None)
    if not torch.equal(zero["o_x"], repeat["o_x"]) or not torch.equal(zero["e"], repeat["e"]):
        raise ValueError("Clean native attention replay is not repeatable")
    clean_o = receiver.coefficient(zero["o_x"])
    ex = row["example"]
    condition = ex["metadata"]["condition"]
    domain = ex["metadata"]["domain"]
    archived = profile[ex["example_id"], "second_endpoint", o.key]["e"]
    o_floor = abs(float(clean_o) - archived) * pool.scale(o, receiver)
    arms = [("remove_message", strength, None, None) for strength in STRENGTHS]
    if condition in ("reference", "multi_reference"):
        donor_conditions = DONORS if condition == "reference" else ("multi_swapped_first",)
        for key in donor_conditions:
            donor = group[domain, key]
            donor_entry = profile[donor["example"]["example_id"], earlier_role, v.key]
            if source.active and donor_entry["active"]:
                donor_pos = donor["endpoints"][model]
                donor_eval = capture_value_to_output(
                    net,
                    native(pool.backend, donor, model, "second_endpoint"),
                    vs,
                    ospec,
                    donor_pos[earlier_role]["position"],
                    donor_pos["second_endpoint"]["position"],
                    pool.factor(v, donor, earlier_role),
                    0.0,
                    None,
                )
                arms.append((key, 1.0, float(donor_eval["e"]), donor_entry))
            else:
                yield {
                    "arm": key,
                    "status": "inactive_donor_or_recipient",
                    "sender": v.key,
                    "receiver": o.key,
                    "donor_anchor": donor_entry["anchor"],
                }
    auxiliary = {}
    if condition == "multi_reference":
        role = "other_first"
        anchor = recipient[role]
        factor = pool.factor(v, row, role)
        auxiliary["remove_distractor"] = (v, factor, anchor)
        arms.append(("remove_distractor", 1.0, None, None))
    if source.active:
        source_input = capture_matrix_io(net, native(pool.backend, row, model, earlier_role), [vs])[
            v.matrix
        ][0][0]
        row_index = pool.indices[earlier["anchor"]]
        indices = pool.binary[v.gate.site][row_index].nonzero(as_tuple=True)[0].tolist()
        candidate_norm = abs(float(zero["e"])) * float(source.write.double().norm())
        options = []
        for n in indices:
            if n == feature:
                continue
            c = component(model, layer, "v", n)
            f = pool.factor(c, row, earlier_role)
            e = float(f.coefficient(source_input))
            write_norm = float(f.write.double().norm())
            if e != 0 and write_norm > 0:
                options.append((abs(abs(e) * write_norm - candidate_norm), n, e, write_norm))
        if options and candidate_norm > 0:
            _, n, e, write_norm = min(options)
            control = component(model, layer, "v", n)
            auxiliary["exploratory_active_V"] = (
                control,
                pool.factor(control, row, earlier_role),
                earlier,
            )
            replacement = e - math.copysign(candidate_norm / write_norm, e)
            arms.append(("exploratory_active_V", 1.0, replacement, None))
    # A historical L22 O cannot feed the earlier Granite L18 target.
    local = LOCAL[model] == layer
    if local:
        clean, act, _, ids, paths = clean_bundle
        f = [pool.factor(c, row, "second_endpoint") for c in ids]
        gate, up, down = f
        o_zero = replay_receiver_input(
            net, inputs, ospec.module_path, paths[1], torch.zeros_like(receiver.write)
        )
        if not torch.equal(o_zero.mlp_input, clean.native_input):
            raise ValueError("Independent clean O and native MLP captures disagree")
        batched = replay_output_component(
            net,
            row["models"][model]["input_ids"],
            layer,
            target["position"],
            torch.zeros_like(receiver.write)[None, :],
            device=pool.backend.device,
        )
        if any(not torch.equal(x[0], x[1]) for x in batched.values()):
            raise ValueError("Batched no-op produced nonidentical records")
        floors = {
            c.key: abs(
                float(fc.coefficient(x)) - float(fc.coefficient(batched[c.matrix.matrix][0]))
            )
            * pool.scale(c, fc)
            for c, fc, x in zip(
                ids, f, (clean.native_input, clean.native_input, clean.hidden), strict=True
            )
        }
    if local:
        arms.extend(("direct_O", strength, None, None) for strength in STRENGTHS)
    for kind, strength, donor, donor_entry in arms:
        sender, factor, anchor = auxiliary.get(kind, (v, source, earlier))
        if kind == "direct_O":
            sender, factor, anchor = o, receiver, target
            delta_e = -strength * clean_o.double()
        else:
            trial = (net, inputs, vs, ospec, anchor["position"], target["position"], factor)
            baseline_source = (
                zero if kind not in auxiliary else capture_value_to_output(*trial, 0.0, None)
            )
            edit = capture_value_to_output(*trial, strength, donor)
            if not torch.equal(baseline_source["e"], edit["e"]):
                raise ValueError("A recipient-local intervention changed the source read")
            delta_e = coefficient_change(receiver, zero["o_x"], edit["o_x"])
        edited = clean_o.double() + delta_e
        result = {
            "arm": kind,
            "strength": strength,
            "status": "measured",
            "sender": sender.key,
            "sender_bank": sender.gate.site,
            "receiver": o.key,
            "receiver_bank": o.gate.site,
            "source": anchor,
            "target": target,
            "source_active": factor.active,
            "receiver_active": receiver.active,
            "donor_anchor": None if donor_entry is None else donor_entry["anchor"],
            "replacement_coefficient": donor,
            "donor_batched_coefficient": None if donor_entry is None else donor_entry["e"],
            "clean_o_e": float(clean_o),
            "edited_o_e": float(edited),
            "signed_o_delta": float(delta_e),
            "normalized_o_delta": abs(float(delta_e)) * pool.scale(o, receiver),
            "o_backend_disagreement": o_floor,
        }
        if local:
            delta_write = delta_e.float() * receiver.write
            digest = hashlib.sha256(f"{earlier['anchor']}/{o.key}".encode()).hexdigest()
            generator = torch.Generator(device=pool.backend.device).manual_seed(
                int(digest[:12], 16)
            )
            direction = torch.randn(
                receiver.write.shape, generator=generator, device=pool.backend.device
            )
            main_controls = {
                "mediated": (delta_write, False),
                "restore_O": (torch.zeros_like(delta_write), False),
                "restore_Up": (delta_write, True),
                "matched_norm_O": (direction * (delta_write.norm() / direction.norm()), False),
            }
            result["receiver_arms"] = {}
            result["mlp_backend_disagreement"] = floors
            for name, (write, restore_up) in main_controls.items():
                trace = replay_receiver_input(net, inputs, ospec.module_path, paths[1], write)
                changes = replay_mlp_receivers(
                    clean, trace.mlp_input, act, up, down, gate, restore_up=restore_up
                )
                result["receiver_arms"][name] = {
                    "applied_o_write_norm": float(
                        (trace.attention_write.double() - o_zero.attention_write.double()).norm()
                    ),
                    "receivers": {
                        label: describe(c, changes[label], fc, pool)
                        for label, c, fc in zip(("gate", "up", "down"), ids, f, strict=True)
                    },
                }
        yield result


def run(args):
    if os.environ.get("EXPERIMENT_C_BINDING_GPU_AUTHORIZED") != "1" or not os.environ.get(
        "SLURM_JOB_ID"
    ):
        raise ValueError("A separately authorized Slurm discovery allocation is required")
    config, ref = read_contract(args.config)
    prep = sealed(args.prepared, "PREPARED")
    cache = sealed(args.background, "COMPLETE")
    if (config["experiment_id"], prep["dataset"], prep["checkpointSha256"]) != (
        DATASET,
        DATASET,
        CHECKPOINT,
    ):
        raise ValueError("Unexpected experimental contract")
    if prep["configSha256"] != sha256_file(args.config) or prep["backgroundSha256"] != sha256_file(
        args.background / "manifest.json"
    ):
        raise ValueError("Manipulated contract or background set")
    groups = read(verified(args.prepared, prep, "pools.json"))["discovery"]
    if [g["background"] for g in groups] != list(BACKGROUND["discovery"]):
        raise ValueError("Discovery pool coordinates changed")
    with verified(args.prepared, prep, "discovery.jsonl").open() as stream:
        known = {r["example"]["example_id"]: r for r in map(json.loads, stream)}
    args.output.mkdir()
    start = time.monotonic()
    backend = V31CheckpointBackend(backend_options(ref), work_dir=args.output / "backend")
    importance, _ = _load_references(Path(ref["components"]["reference_posthoc_root"]))
    names = []
    try:
        for i, g in enumerate(groups[: args.families]):
            rows = [known[k] for k in g["examples"]]
            group = {
                (r["example"]["metadata"]["domain"], r["example"]["metadata"]["condition"]): r
                for r in rows
            }
            natural = read_cached(args.background, cache, g["background"])
            task = task_pool_from_verified(rows, mechanism=DATASET)
            joined = merge_task_and_background(task, natural, pool_anchors=2048)
            pool = Pool(backend, rows, joined, importance)
            output = []
            for model in LOCAL:
                profiles = pool.readings(model)
                for domain in DOMAINS:
                    for case in (
                        "reference",
                        "between",
                        "mentions",
                        "product_ids",
                        "multi_reference",
                    ):
                        row = group[domain, case]
                        bundle = pool.local(model, row)
                        arms = list(local_arms(pool, model, row, bundle[0], bundle[1], bundle[3]))
                        transported = (
                            list(attention_case(pool, model, row, group, profiles, bundle))
                            if model in ATTENTION
                            else []
                        )
                        output.append(
                            {
                                "model": model,
                                "example": row["example"],
                                "positions": row["endpoints"][model],
                                "local_arms": arms,
                                "attention_arms": transported,
                            }
                        )
                name = f"family-{i:02d}-{model}-profiles.json"
                write_json(args.output / name, list(profiles.values()))
                names.append(name)
            name = f"family-{i:02d}-interventions.json"
            write_json(args.output / name, output)
            names.append(name)
            print(f"Completed family {i + 1} of {args.families}", flush=True)
        manifest = {
            "dataset": DATASET,
            "split": "discovery",
            "families": args.families,
            "checkpointSha256": CHECKPOINT,
            "preparationSha256": sha256_file(args.prepared / "manifest.json"),
            "backgroundSha256": sha256_file(args.background / "manifest.json"),
            "elapsedSeconds": time.monotonic() - start,
            "peakGpuAllocatedBytes": torch.cuda.max_memory_allocated(),
            "backend": backend.provenance(),
            "runtime": runtime_provenance(),
            "artifacts": {n: sha256_file(args.output / n) for n in names},
        }
        write_json(args.output / "manifest.json", manifest)
        (args.output / "COMPLETE").write_text(sha256_file(args.output / "manifest.json") + "\n")
    finally:
        backend.close()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "background", "output"):
        args.add_argument(f"--{name}", required=True, type=Path)
    args.add_argument("--families", choices=range(1, 9), type=int, default=8)
    run(args.parse_args())


if __name__ == "__main__":
    main()
