"""Compare recipient-fitted static factors with equally sized external writes."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA, sample_strata
from experiments.toy_amplify_v1.metrics import paired
from experiments.toy_amplify_v1.run import BATCH, predict, save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_direct_transplant_v1.cases import local_cases
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_split_carry_v1.cases import joined_cubes
from experiments.toy_transplant_v1.edit import apply, operators
from experiments.toy_transplant_v1.run import reverse_heldout, weights_signature
from experiments.toy_transplant_verification_v1.run import (
    CELLS,
    incoming,
    interactions,
    pack,
    save_inputs,
)
from experiments.toy_transplant_verification_v1.run import load as frozen_load

from .fit import OWNER, STUDY, history

GRID = (0., .1, .25, .5)
ARMS = ("native", "direct", "recipient", "random", "bias")
COMPARATORS = ("native", "direct", "random", "bias")


def setup(args):
    receipt = load_json(args.fit / "fit_receipt.json")
    if (receipt["status"] != ("SMOKE" if args.smoke else "FIT_COMPLETE")
            or receipt["protocol_sha256"] != sha256(STUDY / "PROTOCOL.md")):
        raise ValueError("Fit receipt does not match the frozen protocol")
    data, tap, direct, _, _, frozen = frozen_load(args.archive, args.weak_run)
    frozen_identity = ("reference_commit", "previous_bundle_sha256", "checkpoint",
                       "groups", "random_nodes", "slots", "frozen_choice")
    if any(receipt["weak"][key] != frozen[key] for key in frozen_identity):
        raise ValueError("Weak model or operator registry differs")
    f = args.fit / "recipient_fit.pt"
    inputs = args.fit / "fit_inputs.npz"
    if sha256(f) != receipt["fit_sha256"] or sha256(inputs) != receipt["fit_inputs_sha256"]:
        raise ValueError("Recipient factors or fit corpus changed")
    pipeline, _ = legacy_modules(args.archive / "code")
    fitted = pipeline.Comps(SimpleNamespace(taps={OWNER: tap}), 1024)
    fitted.load_state_dict(torch.load(f, weights_only=True, map_location="cpu")["factors"])
    fitted.requires_grad_(False)
    local = operators(tap, fitted, [n for nodes in frozen["groups"].values() for n in nodes])
    random = operators(tap, fitted, frozen["random_nodes"])
    if set(local) != set(direct) or set(random) != set(direct):
        raise ValueError("Unmatched projection, layer, or token")
    seen, prior_hashes = history()
    assert receipt["prior_input_hashes"] == prior_hashes
    with np.load(inputs, allow_pickle=False) as corpus:
        for rows in corpus.values():
            d, e = torch.tensor(rows).long().unbind(-1)
            for a, b in zip(d, e, strict=True):
                seen.update((case_id(a, b), case_id(b, a)))
    return data, tap, direct, local, random, seen, receipt


@torch.no_grad()
def measure(actor, case, direct, local, random, dose, *, bias=None):
    payload = {}
    shape = case["truth"].shape[:-1]

    def keep(name, x):
        payload.setdefault(name, []).append(x)

    for ids in case["tokens"].split(BATCH):
        native = actor.run(ids)[0]
        a, budget = apply(actor, ids, direct, dose)
        b, local_norm = apply(actor, ids, local, dose, budgets=budget if dose else None)
        c, sham_norm = apply(actor, ids, random, dose, budgets=budget if dose else None)
        if dose == 0 and any(not torch.equal(x, native) for x in (a, b, c)):
            raise ValueError("Zero does not reproduce native logits")
        runs = {"native": native, "direct": a, "recipient": b, "random": c}
        if bias is not None:
            biased = native.clone()
            biased[:, 12, 1] += bias
            runs["bias"] = biased
        for arm, logits in runs.items():
            keep(f"{arm}_digits", predict(logits))
            keep(f"{arm}_overflow", logits[:, 12].numpy())
        if dose:
            for arm, norms in (("direct", budget), ("recipient", local_norm), ("random", sham_norm)):
                keep(f"{arm}_norms", torch.stack([norms[k] for k in direct]).T.numpy())
    return {k: np.concatenate(v).reshape(*shape, -1) for k, v in payload.items()}


def general_case(data, n, split, seed, seen):
    rows = sample_strata(data, n, split, seed, seen)
    output = pack(data, torch.cat(list(rows.values())))
    output["category"] = np.repeat(np.arange(len(STRATA)), n)
    return output


def ratios(raw):
    direct = raw["direct_norms"]
    active = direct > 1e-9
    return {k: {"nonzero": int(active.sum()),
                "within_1pct": int((active & (np.abs(raw[f"{k}_norms"] - direct) <= .01*direct)).sum()),
                "zero": int((active & (raw[f"{k}_norms"] <= 1e-9)).sum())}
            for k in ("recipient", "random")}


def general_stats(raw, case):
    strata = {k: case["category"] == i for i, k in enumerate(STRATA)}
    strata["carry"] = case["category"] > 0
    base = raw["native_digits"]
    pairs = [(a, "native") for a in ARMS] + [("recipient", b) for b in COMPARATORS if b != "native"]
    return {f"{a}_vs_{b}": {c: paired(raw[f"{a}_digits"][mask], base[mask], raw[f"{b}_digits"][mask],
                                       case["truth"][mask], case["prop"][mask], case["dependent"][mask],
                                       case["category"][mask])
                            for c, mask in strata.items()} for a, b in pairs}


def factorial_stats(raw, case):
    boot = draws(case["orientation"], seed=1847131)
    truth = case["truth"][:, :, 0]
    accuracy = {a: raw[f"{a}_digits"][:, :, 0] == truth for a in ARMS}
    bias = {a: raw[f"{a}_overflow"][:, :, 1] - raw[f"{a}_overflow"][:, :, 0] for a in ARMS}
    effects = {a: interactions(values) for a, values in bias.items()}
    false = {a: (raw[f"{a}_digits"][:, [0, 1, 3], 0] == 1).mean(1) for a in ARMS}
    return {
        "arms": {a: {"cells": {c: {"overflow": summary(accuracy[a][:, i], boot),
                                    "margin": summary(bias[a][:, i], boot)}
                               for i, c in enumerate(CELLS)},
                     "carry_response": {str(i+8): summary(v, boot) for i, v in enumerate(incoming(bias[a]).T)},
                     "interaction": {s: summary(v, boot) for s, v in effects[a].items()},
                     "false_generation": summary(false[a], boot)}
                 for a in ARMS},
        "comparisons": {a: {"interaction": {s: summary(effects["recipient"][s] - effects[a][s], boot)
                                              for s in ("8", "10")},
                            "target_overflow": summary(accuracy["recipient"][:, 4].astype(float) - accuracy[a][:, 4], boot),
                            "false_generation": summary(false["recipient"] - false[a], boot)}
                        for a in COMPARATORS},
    }


def select(rows, no_carry):
    active = [r for r in rows if r["lambda"] > 0.]
    safe = [r for r in active if r["recipient"]["no_carry"] >= no_carry - .01]
    chosen = max(safe or active, key=lambda row: (
        row["recipient"]["carry"], row["recipient"]["no_carry"], -row["lambda"]))
    return {"lambda": chosen["lambda"], "passes_discovery_no_carry": bool(safe)}


def success(gen, matching):
    head = gen["recipient_vs_native"]["carry"]
    return (head["difference"]["exact"] >= .02
            and all(gen[f"recipient_vs_{a}"]["carry"]["ci95"]["exact"][0] > 0 for a in COMPARATORS)
            and gen["recipient_vs_native"]["no_carry"]["ci95"]["exact"][0] >= -.01
            and all(x["nonzero"] > 0 and x["within_1pct"] >= .95*x["nonzero"] for x in matching.values()))


def run(args):
    torch.set_num_threads(2 if args.smoke else 4)
    data, actor, direct, local, random, seen, fit = setup(args)
    out = args.out
    out.mkdir()
    nd, nc, nf, ng = (8, 8, 8, 8) if args.smoke else (256, 64, 128, 1024)
    discovery = general_case(data, nd, "validation", 173193013, seen)
    known = {"discovery_inputs.npz": save_inputs(out / "discovery_inputs.npz", discovery)}
    screens, screens_raw = [], {}
    for dose in GRID:
        preds = measure(actor, discovery, direct, local, random, dose)
        row = {"lambda": dose}
        for arm in ARMS[:-1]:
            correct = (preds[f"{arm}_digits"] == discovery["truth"]).all(1)
            row[arm] = {"carry": float(correct[discovery["category"] > 0].mean()),
                        "no_carry": float(correct[discovery["category"] == 0].mean())}
            screens_raw[f"{dose}_{arm}"] = preds[f"{arm}_digits"]
        screens.append(row)
        print("Screen", dose, row, flush=True)
    choice = select(screens, screens[0]["native"]["no_carry"])
    dose = choice["lambda"]
    known["discovery_predictions.npz"] = save_arrays(out / "discovery_predictions.npz", screens_raw)
    calibration = local_cases(data, nc, "validation", 5, torch.Generator().manual_seed(1044961), seen)
    cal = pack(data, torch.cat(list(calibration.values())))
    scored = measure(actor, cal, direct, local, random, dose)
    shifts = (scored["recipient_overflow"][:, 1] - scored["recipient_overflow"][:, 0]
              - scored["native_overflow"][:, 1] + scored["native_overflow"][:, 0])
    intercept = float(shifts.astype(np.float64).mean())
    known["calibration_inputs.npz"] = save_inputs(out / "calibration_inputs.npz", cal)
    known["calibration_shifts.npz"] = save_arrays(out / "calibration_shifts.npz", {"delta": shifts})
    write(out / "freeze.json", {"choice": choice, "bias": intercept, "discovery": screens,
                                "fit_receipt_sha256": sha256(args.fit / "fit_receipt.json"),
                                "discovery_sha256": known,
                                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})
    (out/"freeze.json").chmod(0o444)
    print("Frozen", choice, "bias", intercept, flush=True)

    general = general_case(reverse_heldout(data), ng, "confirmation", 20448019, seen)
    joined = joined_cubes(data, nf, 5, 74319061, seen, shams=False)
    operands = torch.stack([torch.stack(joined["cells"][c], -1) for c in CELLS], 1)
    factorial = pack(data, operands)
    factorial["orientation"] = joined["source_changed_d"].numpy()
    raw_g = measure(actor, general, direct, local, random, dose, bias=intercept)
    raw_f = measure(actor, factorial, direct, local, random, dose, bias=intercept)
    if weights_signature(actor) != fit["weak"]["checkpoint"]["tensor_sha256"]:
        raise ValueError("Evaluation changed recipient weights")
    checks = {}
    for name, example, raw in (("general", general, raw_g), ("matched", factorial, raw_f)):
        checks[f"{name}_inputs.npz"] = save_inputs(out / f"{name}_inputs.npz", example)
        checks[f"{name}_predictions.npz"] = save_arrays(out / f"{name}_predictions.npz", raw)
    gen, fac = general_stats(raw_g, general), factorial_stats(raw_f, factorial)
    matching = ratios(raw_g)
    gate_pass = success(gen, matching)
    write(out / "result.json", {"general": gen, "matched": fac, "settings": choice, "bias": intercept,
        "norm_audits": {"general": matching, "matched": ratios(raw_f)}, "extend": gate_pass,
        "frozen_sha256": sha256(out / "freeze.json"), "holdout_sha256": checks,
        "n_factorial_tuples": nf, "n_general_by_cohort": ng, "smoke": args.smoke})
    print("Measured", {"seed": 3003, "extend": gate_pass}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "fit", "out"):
        ap.add_argument(f"--{key}", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    run(ap.parse_args())
