"""CPU late fit using the archived objectives and cached frozen codes."""
from __future__ import annotations

import argparse
import subprocess
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.edit import physical_slots
from experiments.toy_amplify_v1.run import predict, save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.cases import CELLS
from experiments.toy_transplant_v1.donor import (
    FIT_BATCH,
    FIT_COMPONENT_STEPS,
    FIT_READOUT_STEPS,
    faithfulness,
    reference,
    validate_roles,
)
from experiments.toy_transplant_v1.run import weights_signature
from experiments.toy_transplant_verification_v1.run import history as previous_history
from experiments.toy_transplant_verification_v1.run import load as frozen_load

STUDY = Path(__file__).parent
PREVIOUS = Path("experiments/toy_transplant_verification_v1/results/raw")
ENCODE_CHUNK = 384
THREADS = 6
REPLAY_BATCHES = 24
OWNER = 13
CPU = torch.device("cpu")


def history():
    seen, recorded = previous_history()
    for f in sorted(PREVIOUS.glob("*_inputs.npz")):
        recorded[str(f)] = sha256(f)
        with np.load(f, allow_pickle=False) as rows:
            d, e = torch.tensor(rows["operands"]).long().reshape(-1, 5, 2).unbind(-1)
            seen.update(case_id(a, b) for a, b in zip(d, e, strict=True))
    return seen, recorded


def draw(data, count, split, rng, seen):
    result = []
    while len(result) < count:
        d, e = data.sample(2 * (count - len(result)), split, rng, CPU)
        for a, b in zip(d, e, strict=True):
            key = case_id(a, b)
            reverse = case_id(b, a)
            if key in seen or reverse in seen:
                continue
            result.append(torch.stack((a, b), -1))
            seen.update((key, reverse))
            if len(result) == count:
                break
    return torch.stack(result)


@torch.no_grad()
def frozen_codes(world, enc, ids, tokens):
    inputs, _, _, _ = world.states(tokens, ids)
    return {p: enc[p].code({m: inputs[m][p] for m in ids}, chunk=ENCODE_CHUNK) for p in world.sites}


def archived_role_rows(smoke):
    path = PREVIOUS / "matched_inputs.npz"
    with np.load(path, allow_pickle=False) as f:
        orientation = f["source_changed_d"]
        n = 2 if smoke else 16
        pick = np.sort(np.r_[np.flatnonzero(orientation)[:n], np.flatnonzero(~orientation)[:n]])
        operands = torch.tensor(f["operands"][pick]).long()
    return {c: tuple(operands[:, i].unbind(-1)) for i, c in enumerate(CELLS)}, sha256(path)


def steps(cache, count, rng):
    done = 0
    while done < count:
        for index in torch.randperm(len(cache), generator=rng).tolist():
            yield done, cache[index]
            done += 1
            if done == count:
                break


def advance(optimizer, loss, schedule):
    for group in optimizer.param_groups:
        group["lr"] = .002 * schedule
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


@torch.no_grad()
def matrix_replacement(actor, comps, support, data, inputs, matrix_set):
    d, e = inputs.unbind(-1)
    tokens = data.tokens(d, e)
    clean = predict(actor.run(tokens)[0])
    truth = data.by_position(data.labels(d, e, "sum")).numpy()

    def hook(matrix, x, result):
        if matrix not in matrix_set:
            return None
        bit = support[actor.site_of[matrix[1]]]
        return comps.yhat(OWNER, matrix, x.flatten(0, 1).float(), bit.float()).reshape_as(result)

    reconstructed = predict(actor.run(tokens, edit=hook)[0])
    return {"native_exact": float((clean == truth).all(1).mean()),
            "rebuilt_exact": float((reconstructed == truth).all(1).mean()),
            "exact_agreement": float((clean == reconstructed).all(1).mean()),
            "digit_agreement": float((clean == reconstructed).mean())}


def fit(args):
    torch.set_num_threads(2 if args.smoke else THREADS)
    out = args.out
    out.mkdir()
    data, actor, _, _, _, weak = frozen_load(args.archive, args.weak_run)
    checkpoint, _, lineage = reference(args.archive)
    pipeline, evaluate = legacy_modules(args.archive / "code")
    state, world, enc, dec, original_ops = evaluate.load_state(
        str(args.archive / "runs/nat_v1"), str(checkpoint), CPU)
    original_ids = tuple(state["S0"])
    assert original_ids == tuple(range(1, 11)) and state["args"]["gate_mode"] == "shared"
    assert state["args"]["seed"] == 2 and state["args"]["anchors"] == "all"
    before = {m: weights_signature(world.taps[m]) for m in original_ids}
    for tap in (actor, *world.taps.values()):
        tap.net.requires_grad_(False)
    torch.manual_seed(60917)
    added = copy(world)
    added.taps, added.models, added.norm = {OWNER: actor}, [OWNER], {}
    world.taps[OWNER] = actor
    world.models.append(OWNER)
    dec.add(OWNER, actor)
    comps = pipeline.Comps(added, state["args"]["C"])
    seen, prior_hashes = history()
    rng = torch.Generator().manual_seed(60919)
    b = 8 if args.smoke else FIT_BATCH
    batches = 2 if args.smoke else REPLAY_BATCHES
    sample = draw(data, b * batches, "discovery", rng, seen)
    audit_rows = draw(data, 8 if args.smoke else 256, "validation", rng, seen)
    role_rows, role_sha = archived_role_rows(args.smoke)
    sample_hash = save_arrays(out / "fit_inputs.npz", {
        "operands": sample.numpy().astype(np.uint8), "faithfulness_operands": audit_rows.numpy().astype(np.uint8),
        **{c: torch.stack(row, -1).numpy().astype(np.uint8) for c, row in role_rows.items()},
    })
    batches_iter = iter(sample.split(b))

    def next_fit_rows(_, split, __):
        assert split == "discovery"
        d, e = next(batches_iter).unbind(-1)
        return {"D": d, "E": e}, data.tokens(d, e)

    added.inputs = next_fit_rows
    added.fit_norms(rng, batches=min(20, batches), B=b)
    world.norm.update(added.norm)
    cache = []
    t0 = time.monotonic()
    for i, operands in enumerate(sample.split(b)):
        ids = data.tokens(*operands.unbind(-1))
        codes = frozen_codes(world, enc, original_ids, ids)
        _, targets, _, xy = world.states(ids, [OWNER], want_xy=True)
        cache.append((codes, targets[OWNER], xy))
        if (i + 1) % 4 == 0:
            print("Cached frozen code batches", i + 1, "/", batches, flush=True)
    support = {k: v > 0 for k, v in frozen_codes(world, enc, original_ids,
               data.tokens(*audit_rows.unbind(-1))).items()}
    role_support = {c: {p: g > 0 for p, g in frozen_codes(world, enc, original_ids,
                    data.tokens(*raw)).items()} for c, raw in role_rows.items()}
    print("Offline reference capture complete", round(time.monotonic() - t0, 2), flush=True)
    events = []

    def log(phase, step, loss, sites=None):
        row = {"phase": phase, "step": step, "loss": float(loss.detach()), "sites": sites,
               "seconds": round(time.monotonic() - t0, 2)}
        events.append(row)
        print("fit", row, flush=True)
        write(out / "fit_progress.json", events)

    nd, nc = (2, 2) if args.smoke else (FIT_READOUT_STEPS, FIT_COMPONENT_STEPS)
    opt = torch.optim.Adam(dec.params([OWNER]), lr=.002)
    rng = torch.Generator().manual_seed(681037)
    for i, (codes, tg, _) in steps(cache, nd, rng):
        loss = sum(pipeline.fvu_layers(tg[p], dec.out(OWNER, p, codes[p]), actor.site_d(p))
                   for p in world.sites) / len(world.sites)
        advance(opt, loss, pipeline.cosine(i, nd))
        if i % 192 == 0 or i == nd - 1:
            log("decoder", i, loss)
    del codes, tg
    for i, (code, _, xy) in enumerate(cache):
        cache[i] = ({p: (g > 0).float() for p, g in code.items()}, None, xy)
    del code, xy
    dec.requires_grad_(False)
    opt = torch.optim.Adam(comps.params([OWNER]), lr=.002)
    for i, (binary, _, xy) in steps(cache, nc, rng):
        per = pipeline.internal_loss(added, comps, xy, binary, [OWNER])
        loss = sum(per.values()) / len(world.sites)
        advance(opt, loss, pipeline.cosine(i, nc))
        if i % 200 == 0 or i == nc - 1:
            log("components", i, loss, {p: float(v.detach()) for p, v in per.items()})
    del cache, binary, xy, opt
    comps.requires_grad_(False)
    print("Checking frozen state and reconstruction", flush=True)
    if (any(not torch.equal(v, state["enc"][k]) for k, v in enc.state_dict().items())
            or any(not torch.equal(v, dec.state_dict()[k]) for k, v in state["dec"].items())
            or any(not torch.equal(v, state["comps"][k]) for k, v in original_ops.state_dict().items())
            or any(weights_signature(world.taps[m]) != before[m] for m in original_ids)
            or weights_signature(actor) != weak["checkpoint"]["tensor_sha256"]):
        raise ValueError("Frozen model, encoder, decoder, or original operators changed")

    roles = dict(weak["groups"])
    roles["propagation"] = roles.pop("transit")
    ids = data.tokens(*audit_rows.unbind(-1))
    reconstruction = faithfulness(pipeline, world, enc, state, dec, comps, OWNER, ids, roles, support=support)
    reconstruction["all_matrices"] = matrix_replacement(actor, comps, support, data, audit_rows, set(actor.mats))
    reconstruction["selected_matrices"] = matrix_replacement(
        actor, comps, support, data, audit_rows, {tuple(node[:2]) for nodes in roles.values() for node in nodes})
    gate_audit = {}
    for role, nodes in roles.items():
        gate_audit[role] = {}
        for cell, banks in role_support.items():
            used = [banks[actor.site_of[mat]].reshape(-1, ids.shape[1], state["args"]["C"])[:, token, codes]
                    for (_, mat, token), codes in physical_slots(nodes).items()]
            gate_audit[role][cell] = float(torch.cat(used, dim=-1).float().mean())
    checks = validate_roles(actor, comps, world, enc, state, data, {"cells": role_rows}, roles, 87313,
                            support=role_support)
    fitted = out / "recipient_fit.pt"
    torch.save({"factors": comps.state_dict(), "readouts": {k: v for k, v in dec.state_dict().items()
                      if k.split(".", 1)[1].startswith(f"{OWNER}|")},
                "norm": added.norm}, fitted)
    write(out / "fit_receipt.json", {
        "status": "SMOKE" if args.smoke else "FIT_COMPLETE", "weak": weak, "lineage": lineage,
        "fit_sha256": sha256(fitted), "fit_inputs_sha256": sample_hash, "prior_input_hashes": prior_hashes,
        "role_audit_input_sha256": role_sha, "fit_seed": 60917, "batches": batches, "batch_size": b,
        "decoder_steps": nd, "component_steps": nc, "reconstruction": reconstruction, "role_checks": checks,
        "gate_audit": {"source_models": list(original_ids), "recipient_only": False,
                       "fractions_by_role_and_cell": gate_audit, "intervention_support": "static"},
        "unchanged": ["reference transformer weights", "reference encoder and thresholds",
                      "reference decoders", "reference rank-one operators", "weak transformer weights"],
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "protocol_sha256": sha256(STUDY / "PROTOCOL.md"), "time_s": time.monotonic()-t0,
    })
    print("Recipient fit sealed", fitted, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "out"):
        ap.add_argument(f"--{key}", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    fit(ap.parse_args())
