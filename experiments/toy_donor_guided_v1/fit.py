"""Capture the M4 computation offline and fit paired seed-3003 interfaces."""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.edit import physical_slots
from experiments.toy_amplify_v1.run import save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_direct_transplant_v1.cases import CELLS, local_cases
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.fit import draw, frozen_codes
from experiments.toy_recipient_adaptation_v1.fit import history as previous_history
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_v1.donor import reference
from experiments.toy_transplant_v1.edit import operators
from experiments.toy_transplant_v1.run import weights_signature
from experiments.toy_transplant_verification_v1.run import load

HERE = Path(__file__).parent
PREVIOUS = Path("experiments/toy_recipient_adaptation_v1/results/raw")
BASE = "18ad99ff18c3117885fc2212a1efefd1916ef5ca"
CPU = torch.device("cpu")
BANKS = ("circuit", "random")
CONTEXTS = ("natural", *CELLS)


def history():
    seen, hashes = previous_history()
    for name in ("fit_inputs.npz", "calibration_inputs.npz", "discovery_inputs.npz",
                 "general_inputs.npz", "matched_inputs.npz"):
        path = PREVIOUS / name
        hashes[str(path)] = sha256(path)
        payload = arrays(path)
        for key in (*CELLS, "operands", "faithfulness_operands"):
            if key in payload:
                remember(seen, payload[key], reverse=False)
    return seen, hashes


def remember(seen, operands, reverse=False):
    d, e = torch.as_tensor(operands).long().reshape(-1, 5, 2).unbind(-1)
    for a, b in zip(d, e, strict=True):
        seen.add(case_id(a, b))
        if reverse:
            seen.add(case_id(b, a))


def corpus(data, seen, smoke):
    natural_old = torch.as_tensor(arrays(PREVIOUS / "fit_inputs.npz")["operands"]).long()
    local_old = torch.as_tensor(arrays(PREVIOUS / "calibration_inputs.npz")["operands"]).long().view(6, 64, 5, 2)
    n_nat, n_old, n_local, n_vnat, n_vlocal = (24, 4, 8, 12, 4) if smoke else (768, 64, 192, 192, 96)
    new_local = local_cases(data, n_local, "validation", 5, torch.Generator().manual_seed(576967), seen)
    valid_local = local_cases(data, n_vlocal, "validation", 5, torch.Generator().manual_seed(576971), seen)
    vnat = draw(data, n_vnat, "validation", torch.Generator().manual_seed(576977), seen)
    train = [natural_old[:n_nat], *(torch.cat((old[:n_old], new_local[key]))
                                  for key, old in zip(CELLS, local_old, strict=True))]
    valid = [vnat, *(valid_local[key] for key in CELLS)]
    rows = torch.cat((*train, *valid))
    tags = np.concatenate([np.full(len(x), j, dtype=np.uint8)
                           for i in (train, valid) for j, x in enumerate(i)])
    return rows, tags, sum(map(len, train))


def at_token(x, tokens, pos):
    return x.reshape(*tokens.shape, -1)[:, pos].float()


@torch.no_grad()
def capture(rows, data, world, encoder, sources, actor, sites, sealed, registry):
    captured = {}
    donor = world.taps[4]
    for i, batch in enumerate(rows.split(128)):
        tokens = data.tokens(*batch.unbind(-1))
        codes = frozen_codes(world, encoder, sources, tokens)
        _, _, dxy = donor.run(tokens, want_xy=True)
        _, _, rxy = actor.run(tokens, want_xy=True)
        for j, (layer, matrix, pos) in enumerate(sites):
            dx, dy = (at_token(x, tokens, pos) for x in dxy[layer, matrix])
            rx, ry = (at_token(x, tokens, pos) for x in rxy[layer, matrix])
            values = {"dx": dx, "dy": dy, "rx": rx, "ry": ry}
            code = at_token(codes[donor.site_of[matrix]], tokens, pos)
            for name in BANKS:
                key = layer, matrix, pos
                op = sealed[name][key]
                values[f"{name}_read"] = dx @ op.v.T
                values[f"{name}_gate"] = code[:, registry[name][key]] > 0.
            for key, value in values.items():
                captured.setdefault(f"{j}_{key}", []).append(value)
        if (i + 1) % 4 == 0:
            print("Offline paired calibration", min((i+1)*128, len(rows)), "/", len(rows), flush=True)
    return {k: torch.cat(v) for k, v in captured.items()}


def adapt(raw, cut, sites, sealed):
    from .adapters import logistic, procrustes, ridge

    banks = {k: {} for k in BANKS}
    alignment = {}
    for layer, matrix, _ in sites:
        key = layer, matrix
        if key in alignment:
            continue
        indices = [i for i, s in enumerate(sites) if s[:2] == key]
        old, new = (torch.cat([raw[f"{i}_{field}"][:cut] for i in indices]) for field in ("dy", "ry"))
        alignment[key] = procrustes(old, new)
    for i, site in enumerate(sites):
        rx = raw[f"{i}_rx"][:cut]
        b, _, _ = alignment[site[:2]]
        for name in BANKS:
            gate, offset = logistic(rx, raw[f"{i}_{name}_gate"][:cut])
            banks[name][site] = {
                "v": ridge(rx, raw[f"{i}_{name}_read"][:cut]),
                "u": sealed[name][site].u @ b, "gate": gate, "intercept": offset}
    return banks, alignment


def quality(raw, cut, tags, sites, model, alignment, registry, sealed):
    from .adapters import gate_metrics, read_metrics

    use = {k: torch.from_numpy(tags[cut:] == i) for i, k in enumerate(CONTEXTS)}
    use["all"] = torch.ones(len(tags)-cut, dtype=torch.bool)
    rows = {"read_and_gate": [], "write": []}
    for i, site in enumerate(sites):
        dx, dy, rx, ry = (raw[f"{i}_{k}"][cut:] for k in ("dx", "dy", "rx", "ry"))
        b, dm, rm = alignment[site[:2]]
        for context, mask in use.items():
            rows["write"].append({"slot": site, "context": context, "sequences": int(mask.sum()),
                                  "aligned": read_metrics(((dy-dm) @ b)[mask], (ry-rm)[mask]),
                                  "centered_identity": read_metrics((dy-dm)[mask], (ry-rm)[mask])})
        for bank in BANKS:
            m = model[bank][site]
            original = sealed[bank][site]
            truth = raw[f"{i}_{bank}_read"][cut:]
            gate = raw[f"{i}_{bank}_gate"][cut:]
            predicted = rx @ m["v"].T
            predicted_gate = (rx @ m["gate"].T + m["intercept"]) >= 0.
            identity = rx @ original.v.T
            if not torch.equal(dx @ original.v.T, truth):
                torch.testing.assert_close(dx @ original.v.T, truth)
            for ctx, mask in use.items():
                for column, component in enumerate(registry[bank][site]):
                    raw_read = truth[mask, column]
                    rows["read_and_gate"].append({"bank": bank, "slot": site, "component": component,
                        "context": ctx, "read": read_metrics(predicted[mask, column], raw_read),
                        "unadapted_read": read_metrics(identity[mask, column], raw_read),
                        "active_read": (read_metrics(predicted[mask, column][gate[mask, column]],
                                        raw_read[gate[mask, column]]) if gate[mask, column].any() else None),
                        "gate": gate_metrics(predicted_gate[mask, column], gate[mask, column])})
    return rows


def run(args):
    started = time.monotonic()
    torch.set_num_threads(4 if args.smoke else 6)
    out = args.out
    out.mkdir()
    data, actor, direct, random, _, meta = load(args.archive, args.weak_run)
    ckpt, _, lineage = reference(args.archive)
    _, evaluate = legacy_modules(args.archive / "code")
    state, world, encoder, _, comps = evaluate.load_state(str(args.archive / "runs/nat_v1"), str(ckpt), CPU)
    actors = (actor, *world.taps.values())
    initial = [weights_signature(a) for a in actors]
    for a in actors:
        a.net.requires_grad_(False)
    encoder.requires_grad_(False)
    comps.requires_grad_(False)
    sources = tuple(state["S0"])
    assert sources == tuple(range(1, 11)) and state["args"]["seed"] == 2
    assert state["args"]["gate_mode"] == "shared" and state["args"]["anchors"] == "all"
    nodes = {"circuit": [n for group in meta["groups"].values() for n in group],
             "random": meta["random_nodes"]}
    registry = {k: physical_slots(x) for k, x in nodes.items()}
    sealed = {"circuit": direct, "random": random}
    sites = list(direct)
    for name in BANKS:
        orig = operators(world.taps[4], comps, nodes[name])
        assert set(orig) == set(sites) and len(nodes[name]) == 54
        for site, op in orig.items():
            expected = sealed[name][site]
            assert op.input_bias is None and expected.input_bias is None
            assert op.to_recipient is None and expected.to_recipient is None
            torch.testing.assert_close(op.v, expected.v, atol=0., rtol=0.)
            torch.testing.assert_close(op.u, expected.u, atol=1e-7, rtol=2e-6)
    seen, older = history()
    rows, tags, cut = corpus(data, seen, args.smoke)
    raw = capture(rows, data, world, encoder, sources, actor, sites, sealed, registry)
    if initial != [weights_signature(a) for a in actors]:
        raise ValueError("Frozen transformer changed")
    assert all(torch.equal(v, state["enc"][k]) for k, v in encoder.state_dict().items())
    assert all(torch.equal(v, state["comps"][k]) for k, v in comps.state_dict().items())
    print("Fitting", cut, "pairs and auditing", len(rows)-cut, "independent pairs", flush=True)
    model, alignment = adapt(raw, cut, sites, sealed)
    results = quality(raw, cut, tags, sites, model, alignment, registry, sealed)
    artifact = out / "adapters.pt"
    torch.save({"banks": model, "alignment": alignment}, artifact)
    checks = {"adapters.pt": sha256(artifact)}
    checks["calibration_inputs.npz"] = save_arrays(out / "calibration_inputs.npz", {
        "operands": rows.numpy().astype(np.uint8), "context": tags,
        "split": np.arange(len(rows)) >= cut})
    # Together with the sealed writes these factors reconstruct each gated donor contribution.
    checks["calibration_activations.npz"] = save_arrays(out / "calibration_activations.npz", {
        **{k: x.numpy() for k, x in raw.items()},
        **{f"{i}_{name}_donor_u": sealed[name][site].u.numpy()
           for i, site in enumerate(sites) for name in BANKS}})
    write(out / "calibration_metrics.json", results)
    checks["calibration_metrics.json"] = sha256(out / "calibration_metrics.json")
    write(out / "fit_receipt.json", {"reference": BASE, "smoke": args.smoke,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "protocol_sha256": sha256(HERE / "PROTOCOL.md"), "artifacts": checks,
        "weak": meta, "lineage": lineage, "historical_inputs": older, "source_ids": sources,
        "fit_sequences": cut, "validation_sequences": len(rows)-cut, "contexts": CONTEXTS,
        "slots": sites, "fn": "ridge_no_intercept+centered_procrustes+linear_logistic",
        "weights_unchanged": True, "time_seconds": time.monotonic()-started})
    print("Adapter fit sealed", artifact, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
