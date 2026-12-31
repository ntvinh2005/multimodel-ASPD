"""Attach late donors to seed 2 and validate the preselected M4 carry roles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.edit import physical_slots
from experiments.toy_amplify_v1.run import predict
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_complex_v1.run import CHECKPOINT, SEED_ROOT
from experiments.toy_cross_model_v1.selection import distinct
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.cases import CELLS

from .edit import operators
from .train import operand_keys

REFERENCE = Path("experiments/toy_mechanism_v1/results/confirmation/result.json.gz")
REFERENCE_GLOBAL = Path("experiments/toy_m4_circuit_v1/results/global/plan.json.gz")
FIT_READOUT_STEPS = 768
FIT_COMPONENT_STEPS = 2400
FIT_BATCH = 128


def reference(archive):
    job = next(row for row in load_json(SEED_ROOT / "completion.json")["seed_jobs"] if row["seed"] == 2)
    checkpoint = Path(job["checkpoint"])
    if sha256(checkpoint) != CHECKPOINT:
        raise ValueError("Seed-2 checkpoint digest mismatch")
    audit = load_json(Path("experiments/toy_completion_v1/results/phase0/audit.json"))
    population = archive / "runs/nat_v1"
    hashes = {}
    for model in audit["source_models"]:
        p = population / Path(model["path"]).name
        hashes[str(p)] = sha256(p)
        if hashes[str(p)] != model["sha256"]:
            raise ValueError(f"Source model changed at {p}")
    for name in ("model.py", "data.py", "pipeline.py", "evaluate.py", "taskdef.py", "train_models.py"):
        p = archive / "code" / name
        hashes[str(p)] = sha256(p)
        if name in ("data.py", "pipeline.py") and hashes[str(p)] != audit["inputs"][f"code/{name}"]["sha256"]:
            raise ValueError(f"Archive code changed at {p}")
    source = load_json(REFERENCE)["plans"]["4"]
    globals_ = load_json(REFERENCE_GLOBAL)["plans"]["5"]
    roles = {"sender": source["A"],
             "propagation": distinct(globals_["keys"], source["positions"]["5"]["local"]["group"]),
             "receiver": source["receiver"], "relay": source["relay"]}
    return checkpoint, roles, {"checkpoint": str(checkpoint), "checkpoint_sha256": CHECKPOINT,
        "source_training_job": job["job"], "historical_plans": {str(p): sha256(p) for p in (REFERENCE, REFERENCE_GLOBAL)},
        "archive": hashes, "population_sha256": sha256(population / "population.json")}


def late_models(archive, checkpoint, strong_dir, device, reserved, out):
    pipeline, evaluate = legacy_modules(archive / "code")
    state, world, enc, dec, old = evaluate.load_state(str(archive / "runs/nat_v1"), str(checkpoint), device)
    if tuple(state["S0"]) != tuple(range(1, 11)) or state["args"]["gate_mode"] != "shared" or state["args"]["anchors"] != "all":
        raise ValueError("Unexpected seed-2 gate construction")
    del old
    torch.manual_seed(60917)
    added = pipeline.World(str(strong_dir), device, anchors=state["args"]["anchors"], site_mode=world.site_mode)
    donor_ids = added.models
    gen = torch.Generator(device=device).manual_seed(60919)
    keys = reserved.to(device).unique()

    def fitting_inputs(n, split, generator):
        if split != "discovery":
            raise ValueError("Late fitting requires discovery operands")
        chunks = []
        collected = 0
        while collected < n:
            operands = world.task.sample(2 * (n - collected), split, generator, device)
            d, e = operands["D"], operands["E"]
            keep = ~torch.isin(operand_keys(d, e), keys)
            part = torch.stack((d[keep], e[keep]), -1)[:n-collected]
            chunks.append(part)
            collected += len(part)
        either = torch.cat(chunks)
        d, e = either.unbind(-1)
        inputs = {"D": d, "E": e}
        return inputs, world.task.tokens(inputs)

    # The addition task's tuple layout is unchanged. The held-out discovery rows are excluded.
    added.inputs = fitting_inputs
    added.fit_norms(gen, batches=20, B=FIT_BATCH)
    world.norm.update(added.norm)
    world.taps.update(added.taps)
    world.models.extend(donor_ids)
    world.inputs = fitting_inputs
    for donor in donor_ids:
        dec.add(donor, added.taps[donor])
    dec.to(device)
    comps = pipeline.Comps(added, state["args"]["C"]).to(device)
    events = []

    def log(row):
        events.append(row)
        write(out / "fit_progress.json", events)
        print("fit", row, flush=True)

    pipeline.train_late(world, enc, dec, state["S0"], donor_ids, gen, FIT_READOUT_STEPS, FIT_BATCH, log=log)
    pipeline.train_comps(world, enc, comps, state["S0"], gen, FIT_COMPONENT_STEPS, FIT_BATCH, log=log, models=donor_ids)
    if any(not torch.equal(v.cpu(), state["enc"][k]) for k, v in enc.state_dict().items()):
        raise ValueError("Seed-2 encoder or shared gate thresholds changed")
    torch.save({"factors": comps.state_dict(), "readouts": {k: v for k, v in dec.state_dict().items()
                if int(k.split(".", 1)[1].split("|", 1)[0]) in donor_ids},
                "normalization": added.norm, "donor_ids": donor_ids}, out / "donor_factors.pt")
    return pipeline, state, world, enc, dec.eval(), comps.eval()


@torch.no_grad()
def frozen_support(world, enc, state, tokens):
    rt, _, _, _ = world.states(tokens, state["S0"])
    return {p: enc[p].code({n: rt[n][p] for n in state["S0"]}) > 0 for p in world.sites}


@torch.no_grad()
def faithfulness(pipeline, world, enc, state, dec, comps, owner, tokens, roles, *, support=None):
    tap = world.taps[owner]
    sites = set(node[:2] for node in map(tuple, distinct(*roles.values())))
    rt, tg, logits, xy = world.states(tokens, [owner], want_xy=True)
    if support is None:
        support = frozen_support(world, enc, state, tokens)
    rows = {}
    for matrix, (x, y) in xy[owner].items():
        gate = support[tap.site_of[matrix[1]]].float()
        rows[f"{matrix[0]}|{matrix[1]}"] = float(pipeline.fvu(y.float(), comps.yhat(owner, matrix, x.float(), gate)))
    def reconstruction(matrix, x, old):
        if matrix not in sites:
            return None
        gate = support[tap.site_of[matrix[1]]].float()
        return comps.yhat(owner, matrix, x.flatten(0, 1).float(), gate).reshape_as(old).to(old.dtype)
    rebuild = predict(tap.run(tokens, edit=reconstruction)[0])
    clean = predict(logits[owner])
    selected = [v for matrix, v in rows.items() if (int(matrix.split("|")[0]), matrix.split("|")[1]) in sites]
    return {"matrix_fvu": rows,
            "activation_fvu": {p: float(pipeline.fvu_layers(tg[owner][p],
                dec.out(owner, p, support[p].float()), tap.site_d(p))) for p in world.sites},
            "selected_matrix_digit_agreement": float((clean == rebuild).mean()),
            "selected_matrix_exact_agreement": float((clean == rebuild).all(1).mean()),
            "eligible": max(selected) <= .25 and float((clean == rebuild).mean()) >= .95}


def calibrate_controls(tap, comps, nodes, tokens, seed, *, forbidden_nodes=None):
    """Matched slots for both one frozen random draw and one local donor comparator."""
    _, _, xy = tap.run(tokens, want_xy=True)
    rng = torch.Generator().manual_seed(seed)
    random, local = [], []
    for (layer, name, pos), features in physical_slots(nodes).items():
        key = f"{tap.n}|{layer}|{name}"
        v = comps.V[key].detach()
        forbidden = {i for l, m, i, _ in (forbidden_nodes or nodes) if (l, m) == (layer, name)}
        ids = [i for i in range(len(v)) if i not in forbidden]
        random.extend([layer, name, ids[j], pos] for j in torch.randperm(len(ids), generator=rng)[:len(features)].tolist())
        x = xy[layer, name][0].reshape(*tokens.shape, -1)[:, pos].float()
        energy = (x @ v.T).square().mean(0).cpu()
        energy[list(forbidden)] = -torch.inf
        local.extend([layer, name, int(j), pos] for j in torch.argsort(energy, descending=True, stable=True)[:len(features)])
    return random, local


def delta_margin(logits):
    return (logits[:, 12, 1] - logits[:, 12, 0]).float()


@torch.no_grad()
def validate_roles(tap, comps, world, encoder, state, data, cubes, roles, seed, *, support=None):
    """Check donor necessity and finite read dependency in matched factorial cells."""
    from .edit import by_matrix

    tokens = {key: data.tokens(*cubes["cells"][key]).to(world.dev) for key in CELLS}
    gate = support if support is not None else {key: frozen_support(world, encoder, state, tokens[key]) for key in CELLS}
    groups = {k: operators(tap, comps, v) for k, v in roles.items()}
    control_nodes, _ = calibrate_controls(tap, comps, distinct(*roles.values()), tokens["c1s9"], seed)
    controls = operators(tap, comps, control_nodes)

    def forward(key, terms=None, *, static=False, target=None, budget=None, restore=None):
        observed, norms = {}, {}
        ids = tokens[key]
        edits = by_matrix(terms or {})
        reads = by_matrix(target or {})
        restorations = {} if restore is None else by_matrix(restore)
        def hook(matrix, x, y):
            out = y.clone() if matrix in edits or matrix in restorations else y
            for pos, op in reads.get(matrix, ()):
                slot = (*matrix, pos)
                g = (1. if static else gate[key][tap.site_of[matrix[1]]].view(*ids.shape, -1)[:, pos, role_ids[slot]])
                observed[slot] = ((x[:, pos].float() @ op.v.T) * g) @ op.u
            for pos, op in edits.get(matrix, ()):
                slot = (*matrix, pos)
                if static or budget is not None:
                    delta = op.write(x[:, pos])
                else:
                    g = gate[key][tap.site_of[matrix[1]]].view(*ids.shape, -1)[:, pos, role_ids[slot]]
                    delta = (((x[:, pos].float() @ op.v.T) * g) @ op.u)
                if budget is not None:
                    n = delta.norm(dim=-1)
                    delta *= torch.where(n > 1e-10, budget[slot] / n.clamp_min(1e-10), 0.)[:, None]
                out[:, pos] = (y[:, pos].float() - delta).to(y.dtype)
                norms[slot] = (out[:, pos].float() - y[:, pos].float()).norm(dim=-1)
            for pos, change in restorations.get(matrix, ()):
                out[:, pos] = (out[:, pos].float() + change).to(y.dtype)
            return out if out is not y else None
        logits, _, _ = tap.run(ids, edit=hook)
        return delta_margin(logits), observed, norms

    result = {}
    for static in (False, True):
        # Both modes use the same held-out discovery operand factorial.
        clean = {key: forward(key)[0] for key in CELLS}
        reference = clean["c1s9"] - clean["c0s9"]
        combined = {}
        for role, group in groups.items():
            role_ids = physical_slots(roles[role])
            control = {k: controls[k] for k in group}
            changes, sham_changes, margins, sham_margins = {}, {}, {}, {}
            for key in CELLS:
                delta, _, budget = forward(key, group, static=static)
                sham, _, _ = forward(key, control, static=True, budget=budget)
                margins[key], sham_margins[key] = delta, sham
                changes[key] = float((clean[key] - delta).mean())
                sham_changes[key] = float((clean[key] - sham).mean())
            on = changes["c1s9"] - changes["c0s9"]
            off = max(abs(changes[f"c1s{s}"] - changes[f"c0s{s}"]) for s in (8, 10))
            matched = sham_changes["c1s9"] - sham_changes["c0s9"]
            per_item = margins["c0s9"] - margins["c1s9"] + sham_margins["c1s9"] - sham_margins["c0s9"]
            draws = np.random.default_rng(seed).integers(len(per_item), size=(2000, len(per_item)))
            ci = np.quantile(per_item.cpu().numpy()[draws].mean(1), (.025, .975)).tolist()
            combined[role] = {"on_loss": on, "off_leakage": off, "matched_loss": matched,
                "versus_matched_ci95": ci, "cells": changes, "matched_cells": sham_changes,
                "validated": on > max(0., .10 * float(reference.mean())) and ci[0] > 0
                    and (role not in ("sender", "propagation") or off < .5 * on)}
        edges = {}
        for parent, child in (("sender", "receiver"), ("propagation", "receiver"), ("receiver", "relay")):
            role_ids = {**physical_slots(roles[parent]), **physical_slots(roles[child])}
            key = "c1s9"
            _, before, _ = forward(key, static=static, target=groups[child])
            ablated, after, bp = forward(key, groups[parent], static=static, target=groups[child])
            placebo = {k: controls[k] for k in groups[parent]}
            _, sham, _ = forward(key, placebo, static=static, target=groups[child], budget=bp)
            restore = {j: before[j] - after[j] for j in before}
            restored, _, _ = forward(key, groups[parent], static=static, restore=restore)
            finite = float(torch.stack([v.norm(dim=-1) for v in restore.values()]).square().sum(0).sqrt().mean())
            matched = float(torch.stack([(before[j] - sham[j]).norm(dim=-1)
                                         for j in before]).square().sum(0).sqrt().mean())
            restoration = float((restored - ablated).mean())
            loss = float((clean[key] - ablated).mean())
            edges[f"{parent}_to_{child}"] = {"finite_write_change": finite, "matched_write_change": matched,
                "margin_restored": restoration,
                "validated": finite > matched and restoration > max(0., .20 * loss)}
        result["static" if static else "shared_gate"] = {"native_contrast": float(reference.mean()),
                                                           "roles": combined, "finite_links": edges}
    return result
