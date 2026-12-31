"""Single CPU confirmation round for frozen original-M4 transplantation."""
from __future__ import annotations

import argparse
import subprocess
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA, sample_strata, targets
from experiments.toy_amplify_v1.metrics import paired
from experiments.toy_amplify_v1.run import BATCH, save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules, module_for
from experiments.toy_direct_transplant_v1.cases import CELLS, local_cases
from experiments.toy_direct_transplant_v1.run import earlier_inputs, roles
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_split_carry_v1.cases import joined_cubes
from experiments.toy_transplant_v1.edit import Operator, apply, physical_slots
from experiments.toy_transplant_v1.run import reverse_heldout, weights_signature

BASE = Path("experiments/toy_direct_transplant_v1/results/raw")
REFERENCE = "54d89465a72f65ab61b87bc3da0e0035022696a5"
GROUPS = ("sender", "transit", "receiver", "relay")
ARMS = ("native", "full", "random", "bias", *(f"without_{g}" for g in GROUPS),
        "sender_only", "transit_only", "sender_transit")
OFFS = ("8", "10")
STRENGTH = .1
QUERY = 12


def load(archive, weak_root):
    previous = load_json(BASE / "provenance.json")
    frozen = load_json(BASE / "frozen.json")
    state = load_json(BASE / "result.json")
    if (sha256(BASE / "frozen.json") != state["frozen_sha256"]
            or sha256(BASE / "provenance.json") != frozen["provenance_sha256"]
            or sha256(BASE / "operators.pt") != frozen["operator_sha256"]
            or frozen["choices"]["3003"]["primary"] != {
                "scope": "connected", "lambda": STRENGTH, "variant": "raw",
                "passes_discovery_no_carry": True,
            }):
        raise ValueError("Frozen treatment or provenance differs")
    specs = roles()["M4"]
    if previous["groups"]["M4"] != specs or [len(specs[g]) for g in GROUPS] != [24, 18, 6, 6]:
        raise ValueError("M4 role partition differs from the archived assay")
    slots = {g: physical_slots(nodes) for g, nodes in specs.items()}
    full_counts = physical_slots([n for g in GROUPS for n in specs[g]])
    if sum(len(x) for x in slots.values()) != len(full_counts):
        raise ValueError("The published partition has overlapping physical slots")
    bank = torch.load(BASE / "operators.pt", weights_only=True, map_location="cpu")
    full = {k: Operator(*t) for k, t in bank["connected"].items()}
    random = {k: Operator(*t) for k, t in bank["random_connected"].items()}
    if set(full_counts) != set(full) or set(full) != set(random):
        raise ValueError("Matrix-token locations do not match the frozen bundle")
    if physical_slots(previous["control_nodes"]["connected"]).keys() != full.keys():
        raise ValueError("Random group registry differs")
    for k, indices in full_counts.items():
        if not all(len(bank_[k].v) == len(bank_[k].u) == len(indices) for bank_ in (full, random)):
            raise ValueError("Unexpected number of rank-one terms")
    exact = previous["weak"]["3003"]
    weights = weak_root / exact["weights"]
    if sha256(weights) != exact["weights_sha256"]:
        raise ValueError("Weak checkpoint digest differs")
    if sha256(archive / "code/data.py") != previous["archive"][str(archive / "code/data.py")]:
        raise ValueError("Historical tokenizer, split or arithmetic code differs")
    if sha256(archive / "code/pipeline.py") != previous["archive"][str(archive / "code/pipeline.py")]:
        raise ValueError("Historical projection implementation differs")
    model, _ = legacy_modules(archive / "code")
    actor = model.Tap(13, str(weights.parent), torch.device("cpu"), exact["spec"], site_mode="four_site_out")
    if actor.spec != model.M.population(weights.parent)[13] or weights_signature(actor) != exact["tensor_sha256"]:
        raise ValueError("Weak model physical identity differs")
    metadata = {"reference_commit": REFERENCE, "previous_bundle_sha256": frozen["operator_sha256"],
                "frozen_choice": frozen["choices"]["3003"]["primary"], "checkpoint": exact,
                "checkpoint_path": str(weights), "slots": [[*k] for k in full],
                "groups": specs, "random_nodes": previous["control_nodes"]["connected"],
                "cpu": True, "torch": torch.__version__,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL.md"))}
    return model.taskdef.data, actor, full, random, slots, metadata


def history():
    seen, hashes = earlier_inputs()
    for filename in ("discovery_inputs.npz", "confirmation_inputs.npz"):
        path = BASE / filename
        hashes[str(path)] = sha256(path)
        with np.load(path, allow_pickle=False) as rows:
            for d, e in zip(*torch.from_numpy(rows["operands"]).long().unbind(-1), strict=True):
                seen.add(case_id(d, e))
    return seen, hashes


def pack(data, operands):
    dims = operands.shape[:-2]
    d, e = operands.reshape(-1, 5, 2).unbind(-1)
    truth, prop, _ = targets(data, operands.reshape(-1, 5, 2))
    return {"tokens": data.tokens(d, e), "operands": operands.numpy().astype(np.uint8),
            "truth": truth.numpy().reshape(*dims, 6).astype(np.uint8),
            "prop": prop.numpy().reshape(*dims, 6),
            "dependent": (truth != data.by_position(data.labels(d, e, "nocarry"))).numpy().reshape(*dims, 6)}


def save_inputs(path, case):
    return save_arrays(path, {**case, "tokens": case["tokens"].numpy()})


def select(full, *used):
    allow = set().union(*used)
    return {slot: op for slot, op in full.items() if slot in allow}


def read_projection(actor, tokens, terms, coefficient_slot, receiver, *, budgets=None):
    layer, matrix, token = coefficient_slot
    read = []

    def capture(_, args):
        read.append(args[0][:, token].float() @ receiver.v.T)

    with module_for(actor, (layer, matrix)).register_forward_pre_hook(capture):
        logits, writes = apply(actor, tokens, terms, STRENGTH if terms else 0., budgets)
    return logits[:, QUERY:18].clone(), read[0], writes


@torch.no_grad()
def calibrate(actor, case, full):
    shifts = []
    for tokens in case["tokens"].split(BATCH):
        before = actor.run(tokens)[0][:, QUERY, :2]
        after = apply(actor, tokens, full, STRENGTH)[0][:, QUERY, :2]
        shifts.append((after[:, 1] - after[:, 0] - before[:, 1] + before[:, 0]).numpy())
    return np.concatenate(shifts)


@torch.no_grad()
def measure(actor, case, full, random, groups, bias, *, restore):
    receiver_slot, = groups["receiver"]
    receiver = full[receiver_slot]
    omit = {f"without_{g}": select(full, *(groups[k] for k in GROUPS if k != g)) for g in GROUPS}
    specific = {"sender_only": select(full, groups["sender"]),
                "transit_only": select(full, groups["transit"]),
                "sender_transit": select(full, groups["sender"], groups["transit"])}
    payload = defaultdict(list)
    for tokens in case["tokens"].split(BATCH):
        def run(terms, batch=tokens, **kwargs):
            return read_projection(actor, batch, terms, receiver_slot, receiver, **kwargs)

        original, clean_coeff, _ = run({})
        if not torch.equal(original, actor.run(tokens)[0][:, QUERY:18]):
            raise ValueError("Lambda zero differs from a native forward")
        edited, edited_coeff, budget = run(full)
        matched, random_coeff, realized = run(random, budgets=budget)
        shifted = original.clone()
        shifted[:, 0, 1] += bias
        observed = {"native": (original, clean_coeff), "full": (edited, edited_coeff),
                    "random": (matched, random_coeff), "bias": (shifted, clean_coeff)}
        for label, terms in (omit | specific).items():
            logits, coeff, _ = run(terms)
            observed[label] = (logits, coeff)
        if restore:
            for role in GROUPS:
                missing = omit[f"without_{role}"]
                restored = select(full, missing, groups[role])
                logits, coeff, _ = run(restored)
                if not torch.equal(logits, edited) or not torch.equal(coeff, edited_coeff):
                    raise ValueError(f"Restoration of {role} is not bit-identical to full")
        for arm, (logits, coeff) in observed.items():
            payload[f"{arm}_digits"].append(logits.argmax(-1).numpy().astype(np.uint8))
            payload[f"{arm}_overflow_logits"].append(logits[:, 0].numpy())
            payload[f"{arm}_receiver_read"].append(coeff.numpy())
        for kind, norms in (("full", budget), ("random", realized)):
            payload[f"{kind}_norms"].append(torch.stack([norms[k] for k in full]).T.numpy())
    shape = case["truth"].shape[:-1]
    return {k: np.concatenate(v).reshape(*shape, -1) for k, v in payload.items()}


def incoming(values):
    """Per-tuple incoming-carry differences by transit sum."""
    paired_values = values.reshape(len(values), 2, 3)
    return paired_values[:, 1] - paired_values[:, 0]


def interactions(values):
    response = incoming(values)
    return {"8": response[:, 1] - response[:, 0], "10": response[:, 1] - response[:, 2]}


def summarize_factorial(case, raw, orientation):
    boot = draws(orientation, seed=804123)
    truth = case["truth"]
    zero = truth[:, [0, 1, 3], 0] == 0
    assert zero.all()
    truth_overflow = truth[:, :, 0]
    voltages = {k: raw[f"{k}_overflow_logits"][:, :, 1] - raw[f"{k}_overflow_logits"][:, :, 0]
                for k in ARMS}
    effects = {k: interactions(v) for k, v in voltages.items()}
    output = {}
    truth_at = {k: raw[f"{k}_digits"][:, :, 0] == truth_overflow for k in ARMS}
    full_right = {k: (raw[f"{k}_digits"] == truth).all(-1) for k in ARMS}
    for name in ARMS:
        pred = raw[f"{name}_digits"]
        fits = truth_at[name]
        metrics = {}
        for index, cell in enumerate(CELLS):
            metrics[cell] = {"overflow": summary(fits[:, index], boot),
                             "margin": summary(voltages[name][:, index], boot),
                             "answer": summary(full_right[name][:, index], boot),
                             "false_generation": summary(pred[:, index, 0] == 1, boot)
                             if np.all(truth_overflow[:, index] == 0) else None}
        output[name] = {
            "cells": metrics, "interaction": {s: summary(effects[name][s], boot) for s in OFFS},
            "carry_response": {str(i + 8): summary(x, boot) for i, x in enumerate(incoming(voltages[name]).T)},
            "pooled_overflow": summary(fits.mean(1), boot),
            "pooled_answer": summary(full_right[name].mean(1), boot),
            "false_generation": summary((pred[:, [0, 1, 3], 0] == 1).mean(1), boot),
            "mean_margin_shift": summary((voltages[name] - voltages["native"]).mean(1), boot),
        }
    pairs = {}
    comparisons = [("full", x) for x in ARMS if x != "full"]
    comparisons.extend((x, "native") for x in ("bias", "random", "sender_only", "transit_only", "sender_transit"))
    comparisons.extend(("sender_transit", a) for a in ("sender_only", "transit_only"))
    for first, second in comparisons:
        a, b = truth_at[first], truth_at[second]
        left, right = full_right[first], full_right[second]
        pairs[f"{first}_vs_{second}"] = {
            "interaction": {s: summary(effects[first][s] - effects[second][s], boot) for s in OFFS},
            "target_overflow": summary(a[:, 4].astype(float) - b[:, 4], boot),
            "pooled_overflow": summary((a.astype(float) - b).mean(1), boot),
            "pooled_answer": summary((left.astype(float) - right).mean(1), boot),
            "false_generation": summary(
                ((raw[f"{first}_digits"][:, [0, 1, 3], 0] == 1).astype(float)
                 - (raw[f"{second}_digits"][:, [0, 1, 3], 0] == 1)).mean(1), boot),
            "overflow_corrected": int((a & ~b).sum()), "overflow_corrupted": int((~a & b).sum()),
        }
    synergies = interactions(voltages["sender_transit"] - voltages["sender_only"]
                             - voltages["transit_only"] + voltages["native"])
    dependencies = {}
    for tag in ("sender", "transit", "receiver", "relay"):
        diff = raw["full_receiver_read"] - raw[f"without_{tag}_receiver_read"]
        dependencies[tag] = [{c: summary(diff[:, i, j], boot) for i, c in enumerate(CELLS)}
                             for j in range(diff.shape[-1])]
    return {"arms": output, "comparisons": pairs, "sender_transit_nonadditivity": {
        s: summary(synergies[s], boot) for s in OFFS}, "finite_receiver_reads": dependencies}


def summarize_general(case, raw):
    region = {name: case["category"] == i for i, name in enumerate(STRATA)}
    region["carry"] = case["category"] != 0
    base = raw["native_digits"]
    output = {}
    for arm in ARMS:
        pred = raw[f"{arm}_digits"]
        output[arm] = {}
        for key, m in region.items():
            result = paired(pred[m], base[m], base[m], case["truth"][m],
                            case["prop"][m], case["dependent"][m], case["category"][m])
            zeros = m & (case["truth"][:, 0] == 0)
            result["false_generation"] = {"true_zero": int(zeros.sum()),
                                          "predicted_one": int((zeros & (pred[:, 0] == 1)).sum())}
            output[arm][key] = result
    return output


def decide(factorial):
    pairs = factorial["comparisons"]

    def contrasts(comparator):
        return all(pairs[f"full_vs_{comparator}"]["interaction"][s]["ci95"][0] > 0 for s in OFFS)

    def target(comparator):
        return pairs[f"full_vs_{comparator}"]["target_overflow"]["ci95"][0] > 0

    necessity = {g: contrasts(f"without_{g}") for g in GROUPS}
    full_gain = pairs["full_vs_native"]["target_overflow"]["mean"]
    bias_gain = pairs["bias_vs_native"]["target_overflow"]["mean"]
    finite = factorial["finite_receiver_reads"]

    def has_target_read(group):
        return any(a * b > 0 for row in finite[group] for a, b in (row["c1s9"]["ci95"],))

    checks = {
        "selective_vs_controls": {a: contrasts(a) for a in ("native", "random", "bias")},
        "target_vs_controls": {a: target(a) for a in ("native", "random", "bias")},
        "necessity_both_off_states": necessity,
        "finite_target_receiver_reads": {g: has_target_read(g) for g in ("sender", "transit")},
        "bias_share_of_target_gain": bias_gain / full_gain if full_gain > 0 else None,
    }
    if (all(checks["selective_vs_controls"].values()) and all(checks["target_vs_controls"].values())
            and necessity["sender"] and necessity["transit"] and (necessity["receiver"] or necessity["relay"])
            and all(checks["finite_target_receiver_reads"].values())):
        outcome = "A"
    elif full_gain > 0 and bias_gain > .5 * full_gain and not contrasts("bias") and not target("bias"):
        outcome = "C"
    else:
        outcome = "B" if target("native") else "inconclusive"
    return {"outcome": outcome, **checks}


def norms_match(raw):
    a, b = raw["full_norms"], raw["random_norms"]
    nz = a > 1e-9
    return {"nonzero": int(nz.sum()), "within_1pct": int((nz & (np.abs(a - b) <= .01 * a)).sum())}


def run(args):
    torch.set_num_threads(2)
    data, actor, full, random, groups, receipt = load(args.archive, args.weak_run)
    seen, hashes = history()
    receipt["history"] = hashes
    args.out.mkdir()
    n, local_n, general_n = (8, 8, 8) if args.smoke else (512, 128, 1024)
    # Independent, equally weighted cells determine the single diagnostic intercept.
    if args.calibration_from:
        prior_lock = load_json(args.calibration_from / "frozen.json")
        digests = prior_lock["calibration_sha256"]
        if (prior_lock["smoke"] or args.smoke or prior_lock["n_by_cell"] != local_n
                or prior_lock["strength"] != STRENGTH
                or prior_lock["receipt"]["previous_bundle_sha256"] != receipt["previous_bundle_sha256"]
                or prior_lock["receipt"]["checkpoint"] != receipt["checkpoint"]
                or prior_lock["receipt"]["history"] != hashes
                or (args.calibration_from / "matched_predictions.npz").exists()):
            raise ValueError("Cannot reuse this calibration")
        for name, expected in digests.items():
            path = args.calibration_from / name
            if sha256(path) != expected:
                raise ValueError("Calibration payload changed")
            copyfile(path, args.out / name)
        with np.load(args.out / "calibration_inputs.npz", allow_pickle=False) as sample:
            d, e = torch.tensor(sample["operands"]).long().unbind(-1)
            assert data.in_split(d, e, "validation").all()
            ids = {case_id(a, b) for a, b in zip(d, e, strict=True)}
            assert len(ids) == local_n * len(CELLS) and not ids.intersection(seen)
            seen.update(ids)
        with np.load(args.out / "calibration_shifts.npz", allow_pickle=False) as trial:
            bias = float(trial["delta"].astype(np.float64).mean())
        if bias != prior_lock["bias"]:
            raise ValueError("Frozen scalar differs from its calibration rows")
        receipt["reused_calibration_freeze_sha256"] = sha256(args.calibration_from / "frozen.json")
    else:
        rng = torch.Generator().manual_seed(98103712 if not args.smoke else 817)
        cells = local_cases(data, local_n, "validation", 5, rng, seen)
        discovery = pack(data, torch.cat(list(cells.values())))
        path = args.out / "calibration_inputs.npz"
        digests = {"calibration_inputs.npz": save_inputs(path, discovery)}
        shifts = calibrate(actor, discovery, full)
        bias = float(shifts.astype(np.float64).mean())
        digests["calibration_shifts.npz"] = save_arrays(args.out / "calibration_shifts.npz", {"delta": shifts})
    write(args.out / "frozen.json", {"bias": bias, "n_by_cell": local_n, "calibration_sha256": digests,
                                     "strength": STRENGTH, "receipt": receipt, "smoke": args.smoke})
    (args.out / "frozen.json").chmod(0o444)
    print("Frozen scalar", bias, flush=True)

    matched = joined_cubes(data, n, 5, 9371549 if not args.smoke else 293, seen, shams=False)
    seen.update(key for row in matched["input_ids"] for key in row)
    operands = torch.stack([torch.stack(matched["cells"][c], -1) for c in CELLS], 1)
    factorial = pack(data, operands)
    factorial["source_changed_d"] = matched["source_changed_d"].numpy()
    factorial["transit_edit_mode"] = matched["transit_edit_mode"].numpy()
    f_hash = save_inputs(args.out / "matched_inputs.npz", factorial)
    raw = measure(actor, factorial, full, random, groups, bias, restore=True)
    f_raw_hash = save_arrays(args.out / "matched_predictions.npz", raw)
    result = summarize_factorial(factorial, raw, factorial["source_changed_d"])
    decision = decide(result)
    print("Matched round", decision, flush=True)
    pools = sample_strata(reverse_heldout(data), general_n, "confirmation",
                          68931001 if not args.smoke else 281, seen)
    general = pack(data, torch.cat(list(pools.values())))
    general["category"] = np.repeat(np.arange(len(STRATA)), general_n)
    g_hash = save_inputs(args.out / "general_inputs.npz", general)
    predictions = measure(actor, general, full, random, groups, bias, restore=False)
    g_raw_hash = save_arrays(args.out / "general_predictions.npz", predictions)
    if weights_signature(actor) != receipt["checkpoint"]["tensor_sha256"]:
        raise ValueError("Native weights changed")
    write(args.out / "result.json", {
        "frozen_sha256": sha256(args.out / "frozen.json"), "bias": bias,
        "factorial": result, "general": summarize_general(general, predictions), "decision": decision,
        "norm_match": {"matched": norms_match(raw), "general": norms_match(predictions)},
        "restoration_bit_exact": list(GROUPS), "native_weight_hash_verified": True,
        "holdout_sha256": dict(zip(("matched_inputs.npz", "matched_predictions.npz", "general_inputs.npz",
                                    "general_predictions.npz"), (f_hash, f_raw_hash, g_hash, g_raw_hash), strict=True)),
        "n_tuples": n, "n_general_by_cohort": general_n, "smoke": args.smoke,
    })
    print("Verified terminal measurements", args.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "weak-run", "out"):
        ap.add_argument(f"--{arg}", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--calibration-from", type=Path)
    run(ap.parse_args())
