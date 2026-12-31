"""Discovery-locked CPU comparisons of donor-guided static and learned-gate writes."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.metrics import paired
from experiments.toy_amplify_v1.run import BATCH, predict, save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_direct_transplant_v1.cases import CELLS, local_cases
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_recipient_adaptation_v1.run import general_case
from experiments.toy_recipient_adaptation_v1.run import setup as old_setup
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_split_carry_v1.cases import joined_cubes
from experiments.toy_transplant_v1.edit import Operator, apply
from experiments.toy_transplant_v1.run import reverse_heldout, weights_signature
from experiments.toy_transplant_verification_v1.run import incoming, interactions, pack, save_inputs

from .adapters import Gated
from .fit import HERE, PREVIOUS, history, remember

GRID = (0., .1, .25, .5, 1.)
MODES = ("raw", "matched")
TREATMENTS = ("static", "gated")
OTHER = ("native", "direct", "direct_reference", "recipient", "random_static", "random_gated")
ARMS = ("native", "direct", "static", "gated", "recipient", "random_static", "random_gated",
        "direct_reference", "bias")


def setup(args):
    from experiments.toy_distributed_v1.run import load_json

    receipt = load_json(args.fit / "fit_receipt.json")
    if (receipt["smoke"] != args.smoke or receipt["protocol_sha256"] != sha256(HERE / "PROTOCOL.md")
            or any(sha256(args.fit / p) != h for p, h in receipt["artifacts"].items())):
        raise ValueError("Adapter provenance or evaluation scale differs")
    parent = argparse.Namespace(archive=args.archive, weak_run=args.weak_run, fit=PREVIOUS, smoke=False)
    data, actor, direct, recipient, _, _, historical = old_setup(parent)
    assert receipt["weak"]["checkpoint"] == historical["weak"]["checkpoint"]
    assert receipt["weak"]["previous_bundle_sha256"] == historical["weak"]["previous_bundle_sha256"]
    assert receipt["weak"]["groups"] == historical["weak"]["groups"]
    bundle = torch.load(args.fit / "adapters.pt", weights_only=True, map_location="cpu")
    banks = {"direct": direct, "recipient": recipient}
    for stem, source in (("", "circuit"), ("random_", "random")):
        static, gated = {}, {}
        for slot in direct:
            a = bundle["banks"][source][slot]
            static[slot] = Operator(a["v"], a["u"])
            gated[slot] = Gated(static[slot], a["gate"], a["intercept"])
            assert static[slot].v.shape == direct[slot].v.shape
            assert static[slot].u.shape == direct[slot].u.shape
        banks[stem + "static"] = static
        banks[stem + "gated"] = gated
    seen, checks = history()
    assert checks == receipt["historical_inputs"]
    remember(seen, arrays(args.fit / "calibration_inputs.npz")["operands"], reverse=True)
    return data, actor, banks, seen, receipt


@torch.no_grad()
def score_batch(actor, ids, banks, strength, mode, *, bias=None, reference=False):
    clean = actor.run(ids)[0]
    result = {"native": clean}
    norms = {}
    result["direct"], budget = apply(actor, ids, banks["direct"], strength)
    for name, bank in banks.items():
        if name != "direct":
            result[name], norms[name] = apply(actor, ids, bank, strength,
                                              budget if strength and mode == "matched" else None)
    norms["direct"] = budget
    if not strength and any(not torch.equal(val, clean) for val in result.values()):
        raise ValueError("Zero strength changed native logits")
    if reference:
        if strength == .1:
            result["direct_reference"], norms["direct_reference"] = result["direct"], budget
        else:
            result["direct_reference"], norms["direct_reference"] = apply(actor, ids, banks["direct"], .1)
    if bias is not None:
        result["bias"] = clean.clone()
        result["bias"][:, 12, 1] += bias
    return result, norms


def measure(actor, case, banks, strength, mode, *, bias=None, reference=False, capture_norms=False):
    pieces = {}
    shape = case["truth"].shape[:-1]
    for ids in case["tokens"].split(BATCH):
        raw, norms = score_batch(actor, ids, banks, strength, mode, bias=bias, reference=reference)
        for arm, logits in raw.items():
            pieces.setdefault(f"{arm}_digits", []).append(predict(logits))
            pieces.setdefault(f"{arm}_overflow", []).append(logits[:, 12].numpy())
        if capture_norms:
            for arm, writes in norms.items():
                pieces.setdefault(f"{arm}_norms", []).append(
                    torch.stack([writes[s] for s in banks["direct"]], dim=-1).numpy())
    return {k: np.concatenate(v).reshape(*shape, -1) for k, v in pieces.items()}


def discovery_row(scored, case, strength):
    answer = case["truth"]
    carry = case["category"] > 0
    row = {"lambda": strength}
    for arm in ("native", "direct", "static", "gated", "recipient", "random_static", "random_gated"):
        correct = (scored[f"{arm}_digits"] == answer).all(1)
        row[arm] = {"carry": float(correct[carry].mean()), "no_carry": float(correct[~carry].mean())}
    return row


def select(rows):
    baseline = rows[0]["native"]["no_carry"]

    def key(pair):
        row, arm = pair
        return row[arm]["carry"], row[arm]["no_carry"], -row["lambda"], arm == "static"

    choices = [(row, arm) for row in rows[1:] for arm in TREATMENTS]
    safe = [(row, arm) for row, arm in choices if row[arm]["no_carry"] >= baseline - .01]
    winner, arm = max(safe or choices, key=key)
    return {"lambda": winner["lambda"], "treatment": arm, "passes_discovery_no_carry": bool(safe)}


def margins(raw, arm):
    return raw[f"{arm}_overflow"][..., 1] - raw[f"{arm}_overflow"][..., 0]


def factorial_stats(raw, case, arm):
    boot = draws(case["orientation"], seed=110487)
    truth = case["truth"][..., 0]
    records, effects, correct, false = {}, {}, {}, {}
    for name in ARMS:
        margin = margins(raw, name)
        correct[name] = raw[f"{name}_digits"][..., 0] == truth
        false[name] = (raw[f"{name}_digits"][:, [0, 1, 3], 0] == 1).mean(1)
        effects[name] = interactions(margin)
        records[name] = {
            "cells": {c: {"overflow": summary(correct[name][:, i], boot),
                          "margin": summary(margin[:, i], boot)} for i, c in enumerate(CELLS)},
            "response": {str(i+8): summary(v, boot) for i, v in enumerate(incoming(margin).T)},
            "interaction": {off: summary(v, boot) for off, v in effects[name].items()},
            "false_generation": summary(false[name], boot),
        }
    comparisons = {name: {
        "target_overflow": summary(correct[arm][:, 4].astype(float) - correct[name][:, 4], boot),
        "false_generation": summary(false[arm] - false[name], boot),
        "interaction": {off: summary(effects[arm][off] - effects[name][off], boot) for off in ("8", "10")}}
        for name in ARMS if name != arm}
    return {"arms": records, "comparisons": comparisons}


def general_stats(raw, case, arm):
    masks = {name: case["category"] == i for i, name in enumerate(STRATA)}
    masks["carry"] = case["category"] > 0
    pairs = [(a, "native") for a in ARMS]
    pairs += [(arm, a) for a in ARMS if a not in ("native", arm)]
    baseline = raw["native_digits"]
    return {f"{a}_vs_{b}": {name: paired(raw[f"{a}_digits"][use], baseline[use], raw[f"{b}_digits"][use],
                    case["truth"][use], case["prop"][use], case["dependent"][use], case["category"][use])
                for name, use in masks.items()} for a, b in pairs}


def audit_budget(raw):
    direct = raw["direct_norms"]
    nz = direct > 1e-9
    return {arm: {"nonzero": int((x > 1e-9).sum()), "reference_nonzero": int(nz.sum()),
                  "within_1pct": int((nz & (np.abs(x-direct) <= .01*direct)).sum()),
                  "active_over_budget": int((x > direct*1.01 + 1e-9).sum()),
                  "norm_sum_over_direct": float(x.astype(np.float64).sum()/direct.astype(np.float64).sum())}
            for arm in ("direct", "direct_reference", "static", "gated", "recipient",
                        "random_static", "random_gated") if (x := raw.get(f"{arm}_norms")) is not None}


def decision(choice, gen, factorial):
    arm = choice["treatment"]
    native = gen[f"{arm}_vs_native"]["carry"]
    target = factorial["comparisons"]["native"]["target_overflow"]
    checks = {"gain_2pp": native["difference"]["exact"] >= .02,
              "native_lower_positive": native["ci95"]["exact"][0] > 0.,
              "no_carry": gen[f"{arm}_vs_native"]["no_carry"]["ci95"]["exact"][0] >= -.01,
              "target_overflow": target["ci95"][0] > 0.}
    controls = ("direct", "direct_reference", "random_static", "random_gated")
    checks.update({f"beats_{b}": gen[f"{arm}_vs_{b}"]["carry"]["ci95"]["exact"][0] > 0.
                   for b in controls})
    specificity = all(factorial["comparisons"][name]["interaction"][off]["ci95"][0] > 0
                      for name in ("native", "direct", f"random_{arm}", "bias") for off in ("8", "10"))
    return {"criteria": checks, "capability": all(checks.values()), "conditional_specificity": specificity,
            "run_omissions": native["ci95"]["exact"][0] > 0 or target["ci95"][0] > 0}


def run(args):
    torch.set_num_threads(4)
    data, actor, banks, seen, receipt = setup(args)
    out = args.out
    out.mkdir()
    nd, nc, ng, nf = (8, 8, 8, 8) if args.smoke else (256, 64, 1024, 512)
    discovery = general_case(data, nd, "validation", 35183017, seen)
    discovery_hash = save_inputs(out / "discovery_inputs.npz", discovery)
    calibrates = local_cases(data, nc, "validation", 5, torch.Generator().manual_seed(35183019), seen)
    cal = pack(data, torch.cat(list(calibrates.values())))
    calibration_hash = save_inputs(out / "bias_inputs.npz", cal)
    lock = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "fit_receipt_sha256": sha256(args.fit / "fit_receipt.json"), "modes": {},
            "files": {"discovery_inputs.npz": discovery_hash, "bias_inputs.npz": calibration_hash}}
    if lock["source_commit"] != receipt["source_commit"]:
        raise ValueError("Execution commit changed between fitting and evaluation")
    for mode in MODES:
        screens, predictions = [], {}
        for strength in GRID:
            raw = measure(actor, discovery, banks, strength, mode)
            screens.append(discovery_row(raw, discovery, strength))
            predictions.update({f"{strength}_{k}": v for k,v in raw.items() if k.endswith("_digits")})
            print("Discovery", mode, screens[-1], flush=True)
        choice = select(screens)
        arm = choice["treatment"]
        bias_eval = measure(actor, cal, banks, choice["lambda"], mode)
        delta = (margins(bias_eval, arm) - margins(bias_eval, "native")).astype(np.float64)
        lock["files"][f"{mode}_discovery_predictions.npz"] = save_arrays(out/f"{mode}_discovery_predictions.npz",
                                                                       predictions)
        lock["files"][f"{mode}_bias_delta.npz"] = save_arrays(out/f"{mode}_bias_delta.npz", {"delta": delta})
        lock["modes"][mode] = {"choice": choice, "bias": float(delta.mean()), "discovery": screens}
    write(out / "freeze.json", lock)
    (out/"freeze.json").chmod(0o444)
    print("Frozen", {k: v["choice"] for k, v in lock["modes"].items()}, flush=True)

    general = general_case(reverse_heldout(data), ng, "confirmation", 35183027, seen)
    tuples = joined_cubes(data, nf, 5, 35183031, seen, shams=False)
    operands = torch.stack([torch.stack(tuples["cells"][c], dim=-1) for c in CELLS], dim=1)
    factorial = pack(data, operands)
    factorial["orientation"] = tuples["source_changed_d"].numpy()
    result = {"frozen_sha256": sha256(out / "freeze.json"), "artifact_sha256": {}, "modes": {},
              "smoke": args.smoke, "n_factorial_tuples": nf, "n_general_by_cohort": ng,
              "complete_mechanism_transfer_supported": False}
    hashes = result["artifact_sha256"]
    for key, case in (("general", general), ("matched", factorial)):
        hashes[f"{key}_inputs.npz"] = save_inputs(out / f"{key}_inputs.npz", case)
    for mode, cfg in lock["modes"].items():
        choice = cfg["choice"]
        a = choice["treatment"]
        raw_g = measure(actor, general, banks, choice["lambda"], mode,
                        bias=cfg["bias"], reference=True, capture_norms=True)
        raw_f = measure(actor, factorial, banks, choice["lambda"], mode,
                        bias=cfg["bias"], reference=True, capture_norms=True)
        for part, payload in (("general", raw_g), ("matched", raw_f)):
            filename = f"{mode}_{part}_predictions.npz"
            hashes[filename] = save_arrays(out / filename, payload)
        gen, fac = general_stats(raw_g, general, a), factorial_stats(raw_f, factorial, a)
        verdict = decision(choice, gen, fac)
        row = {"choice": choice, "general": gen, "matched": fac,
               "budgets": {"general": audit_budget(raw_g), "matched": audit_budget(raw_f)},
               "decision": verdict}
        if verdict["run_omissions"]:
            from .causal import audit

            row["causal"] = audit(actor, general, factorial, banks, receipt["weak"]["groups"],
                                  mode, choice, raw_g, raw_f, out, hashes)
            dependency = row["causal"]["dependencies"]
            connected = all(link["child_write_change_minus_random"]["ci95"][0] > 0 and
                            all(x["ci95"][0] > 0 for x in link["replay_interaction"].values())
                            for link in dependency.values())
            row["causal"]["passes_dependencies"] = connected
            result["complete_mechanism_transfer_supported"] |= (
                mode == "matched" and verdict["capability"] and verdict["conditional_specificity"] and connected)
        result["modes"][mode] = row
        print("Confirmation", mode, verdict, flush=True)
    assert weights_signature(actor) == receipt["weak"]["checkpoint"]["tensor_sha256"]
    write(out / "result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "fit", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
