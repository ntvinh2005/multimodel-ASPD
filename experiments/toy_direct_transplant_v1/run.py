"""Inject original seed-2 M4 rank-one groups into the three frozen weak models."""
from __future__ import annotations

import argparse
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.toy_amplify_v1.edit import physical_slots
from experiments.toy_amplify_v1.metrics import holm, native_report, paired
from experiments.toy_amplify_v1.run import BATCH, predict, prior, save_arrays
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id, excluded_input_ids
from experiments.toy_completion_v1.core import legacy_modules, module_for
from experiments.toy_cross_model_v1.selection import distinct
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_transplant_v1.donor import reference
from experiments.toy_transplant_v1.edit import apply, operators
from experiments.toy_transplant_v1.run import native, reverse_heldout, weights_signature

from .cases import corpus, masks

GRID = (0., .1, .25, .5, 1.)
SCOPES = ("sender", "connected")
DEVICE = torch.device("cpu")
BASELINE_COMMIT = "76afa524bb5207d7f731aafec5229d6941dfece0"
OLD = Path("experiments/toy_transplant_v1/results/job-57613064")
MECHANISM = Path("experiments/toy_mechanism_v1/results/confirmation/result.json.gz")
CROSS = Path("experiments/toy_cross_model_v1/results/raw/M10_digit2.json.gz")
LADDER = Path("experiments/toy_complex_v1/results/ladder/result.json.gz")
ARCH = ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "head_dim", "hidden_act", "rms_norm_eps", "rope_theta",
        "max_position_embeddings", "vocab_size", "attention_bias", "mlp_bias",
        "tie_word_embeddings", "_attn_implementation")


def roles():
    m4 = load_json(MECHANISM)["plans"]["4"]
    m10 = load_json(CROSS)
    ladder = load_json(LADDER)
    chain = ladder["plans"]["M4:chain"]["source"]
    if ([x[:3] for x in m4["A"]] != chain or not m10["roles"]["connected_split"]
            or not all(r["passes"] for r in ladder["rows"] if r["model"] == 4 and r["context"] == "four")):
        raise ValueError("Archived donor evidence differs")
    return {"M4": {"sender": m4["A"], "transit": m4["positions"]["5"]["local"]["group"],
                    "receiver": m4["receiver"], "relay": m4["relay"]},
            "M10": m10["groups"]}


def geometry(tap):
    return {key: getattr(tap.net.config, key) for key in ARCH}


def compatibility(donor, recipient, nodes):
    ref, target = geometry(donor), geometry(recipient)
    differences = {k: [ref[k], target[k]] for k in ARCH if ref[k] != target[k]}
    slots, missing = {}, []
    for layer, matrix, _ in physical_slots(nodes):
        key = f"{layer}|{matrix}"
        old = module_for(donor, (layer, matrix))
        if layer >= recipient.L:
            missing.append(key)
            continue
        new = module_for(recipient, (layer, matrix))
        sizes = [(m.in_features, m.out_features, m.bias is not None) for m in (old, new)]
        slots[key] = sizes
        if type(old) is not type(new) or sizes[0] != sizes[1]:
            differences[key] = sizes
    return {
        "compatible": not (differences or missing), "architecture_differences": differences,
        "missing_layers_by_matrix": sorted(set(missing)), "physical_shapes": slots,
        "input_format": "18 tokens, 13 symbols, five-digit addition from the same archived data.py",
    }


def load(archive, old_run):
    checkpoint, _, identity = reference(archive)
    pipeline, evaluate = legacy_modules(archive / "code")
    state, original, _, _, comps = evaluate.load_state(
        str(archive / "runs/nat_v1"), str(checkpoint), DEVICE
    )
    if (state["args"]["seed"] != 2 or state["args"]["gate_mode"] != "shared"
            or state["S0"] != list(range(1, 11))):
        raise ValueError("Wrong dictionary seed or source registry")
    groups = roles()
    weak_dir = old_run / "weak"
    from_run = Path(OLD / "raw/checkpoint_selections.json")
    picks = load_json(from_run)
    if load_json(old_run / "checkpoint_selections.json") != picks:
        raise ValueError("Weak checkpoint selection receipts differ")
    weak_specs = pipeline.M.population(weak_dir)
    if set(weak_specs) != {11, 12, 13}:
        raise ValueError("Unexpected weak population")
    weak, receipts = {}, {}
    for owner, seed in zip(sorted(weak_specs), (3001, 3002, 3003), strict=True):
        pick = picks[str(owner)]
        record = pick["weak_receipt"]
        weights = weak_dir / f"model_{owner:02d}.pt"
        trajectory = old_run / record["trajectory_checkpoint"]
        if (pick["seed"] != seed or pick["spec"] != weak_specs[owner]
                or sha256(weights) != record["weights_sha256"]
                or sha256(trajectory) != record["trajectory_sha256"]):
            raise ValueError(f"Weak seed {seed} provenance mismatch")
        actor = pipeline.Tap(owner, str(weak_dir), DEVICE, weak_specs[owner], site_mode=original.site_mode)
        receipts[seed] = dict(record, tensor_sha256=weights_signature(actor), model_id=owner,
                              spec=weak_specs[owner])
        weak[seed] = actor
    donor = original.taps[4]
    scopes = {"sender": groups["M4"]["sender"], "connected": distinct(*groups["M4"].values())}
    audit = {seed: {"M4": compatibility(donor, actor, scopes["connected"]),
                    "M10": compatibility(original.taps[10], actor, distinct(*groups["M10"].values()))}
             for seed, actor in weak.items()}
    if not all(row["M4"]["compatible"] for row in audit.values()):
        raise ValueError("This frozen run requires the verified exact M4 matches")
    source_paths = (MECHANISM, CROSS, LADDER, from_run, OLD / "RUNTIME.txt",
                    weak_dir / "population.json")
    identity.update(baseline_commit=BASELINE_COMMIT, device="cpu", torch=torch.__version__,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    protocol_sha256=sha256(Path(__file__).with_name("PROTOCOL.md")),
                    receipts={str(p): sha256(p) for p in source_paths}, weak=receipts, groups=groups,
                    compatibility=audit, donor_architectures={f"M{i}": geometry(original.taps[i]) for i in (4, 10)},
                    weak_run=str(old_run))
    return pipeline.taskdef.data, donor, comps, weak, scopes, identity


def earlier_inputs():
    seen, hashes, _ = prior()
    for root in (Path("experiments/toy_amplify_v1/results/raw"), OLD / "raw"):
        for path in sorted(root.glob("*.npz")):
            if not (path.name.endswith("_inputs.npz") or path.name.endswith("_arrays.npz")):
                continue
            hashes[str(path)] = sha256(path)
            with np.load(path, allow_pickle=False) as rows:
                for d, e in zip(*torch.from_numpy(rows["operands"]).long().unbind(-1), strict=True):
                    seen.add(case_id(d, e))
    path = OLD / "raw/donor_factorial.json"
    hashes[str(path)] = sha256(path)
    seen.update(excluded_input_ids([load_json(path)]))
    return seen, hashes


def controls(scopes, donor, components):
    rng = torch.Generator().manual_seed(1590304)
    blocked = defaultdict(set)
    for layer, name, idx, _ in scopes["connected"]:
        blocked[layer, name].add(idx)
    sets = {}
    for scope in SCOPES:
        selected = []
        for (layer, name, token), indices in physical_slots(scopes[scope]).items():
            allowed = [i for i in range(len(components.V[f"{donor.n}|{layer}|{name}"]))
                       if i not in blocked[layer, name]]
            chosen = torch.randperm(len(allowed), generator=rng)[:len(indices)].tolist()
            selected.extend([layer, name, allowed[i], token] for i in chosen)
        sets[scope] = selected
    return sets


def save_inputs(out, case):
    return save_arrays(out, {**case, "tokens": case["tokens"].numpy()})


def scores(predictions, case):
    return {key: native_report(predictions[m], case["truth"][m], case["prop"][m],
                               case["dependent"][m]) for key, m in masks(case).items()}


def renamed(row):
    for name in ("metrics", "edited", "native", "comparison", "difference", "ci95"):
        if name in row:
            row[name]["carry_dependent"] = row[name].pop("units_propagation")
    return row


def compare(edited, base, reference, case):
    return {key: renamed(paired(edited[m], base[m], reference[m], case["truth"][m],
                                case["prop"][m], case["dependent"][m], case["category"][m]))
            for key, m in masks(case).items()}


def checked_baseline(actor, tokens, terms):
    result = []
    for batch in tokens.split(BATCH):
        clean = actor.run(batch)[0]
        for bank in terms.values():
            zero, norm = apply(actor, batch, bank, 0.)
            if norm or not torch.equal(clean, zero):
                raise ValueError("Lambda zero disagrees with native logits")
        result.append(predict(clean))
    return np.concatenate(result)


@torch.no_grad()
def scale_calibration(actor, tokens, terms):
    numerator = defaultdict(float)
    denominator = defaultdict(float)
    for batch in tokens.split(BATCH):
        _, _, xy = actor.run(batch, want_xy=True)
        for slot, op in terms.items():
            x, y = (v.reshape(*batch.shape, -1)[:, slot[2]] for v in xy[slot[:2]])
            numerator[slot] += float(op.write(x).square().sum())
            denominator[slot] += float(y.float().square().sum())
    ratio = {k: (numerator[k] / max(denominator[k], 1e-20)) ** .5 for k in terms}
    receipt = {"|".join(map(str, k)): {
        "write_over_native_rms_at_lambda_one": v, "factor": min(1., .25 / v) if v > 0 else 1.,
    } for k, v in ratio.items()}
    scales = {k: min(1., .25 / v) if v > 0 else 1. for k, v in ratio.items()}
    return receipt, scales if max(ratio.values()) > 1 else None


def edit_pair(actor, tokens, treatment, control, strength, scale):
    predictions = defaultdict(list)
    amplitudes = defaultdict(list)
    for batch in tokens.split(BATCH):
        full, target = apply(actor, batch, treatment, strength, scales=scale)
        random, aligned = apply(actor, batch, control, strength, budgets=target)
        for arm, logits, norms in (("shared", full, target), ("random", random, aligned)):
            predictions[arm].append(predict(logits))
            amplitudes[arm].append(torch.stack([norms[k] for k in treatment]).T.numpy())
    return {k: np.concatenate(v) for k, v in predictions.items()}, {
        k: np.concatenate(v) for k, v in amplitudes.items()
    }


def select(rows, native_no_carry):
    active = [row for row in rows if row["lambda"] > 0.]
    safe = [row for row in active
            if row["shared"]["no_carry"]["metrics"]["exact"] >= native_no_carry - .01]
    winner = max(safe or active, key=lambda r: (
        r["shared"]["carry"]["metrics"]["exact"], r["shared"]["no_carry"]["metrics"]["exact"],
        -r["lambda"], r["variant"] == "raw", r["scope"] == "sender",
    ))
    return {k: winner[k] for k in ("scope", "lambda", "variant")} | {"passes_discovery_no_carry": bool(safe)}


def screen(actor, case, terms, controls_, base):
    rows, scales, norms = [], {}, {}
    raw = {"native": base}
    native_rows = {k: renamed(r) for k, r in scores(base, case).items()}
    for scope in SCOPES:
        norms[scope], scales[scope] = scale_calibration(actor, case["tokens"], terms[scope])
        modes = ("raw", "normalized") if scales[scope] is not None else ("raw",)
        for variant in modes:
            for strength in GRID:
                if strength:
                    mapped, _ = edit_pair(actor, case["tokens"], terms[scope], controls_[scope], strength,
                                          scales[scope] if variant == "normalized" else None)
                else:
                    mapped = {"shared": base, "random": base}
                row = {"scope": scope, "variant": variant, "lambda": strength}
                for arm, predictions in mapped.items():
                    raw[f"{scope}_{variant}_{strength}_{arm}"] = predictions
                    row[arm] = {k: renamed(r) for k, r in scores(predictions, case).items()}
                rows.append(row)
    anchor = native_rows["no_carry"]["metrics"]["exact"]
    frozen = {scope: select([r for r in rows if r["scope"] == scope], anchor) for scope in SCOPES}
    return rows, native_rows, frozen, select(rows, anchor), norms, scales, raw


def match(norms):
    a, b = norms["shared"], norms["random"]
    positive = a > 1e-9
    close = (np.abs(a - b) <= .01 * a) & positive
    return {"nonzero": int(positive.sum()), "matched_within_1pct": int(close.sum()),
            "missing_direction": int((positive & (b <= 1e-9)).sum())}


def success(analysis):
    b = analysis["shared"]["carry"]
    c = analysis["shared_vs_random"]["carry"]
    no = analysis["shared"]["no_carry"]["ci95"]["exact"][0]
    receipt = analysis["norm_matching"]
    return bool(b["difference"]["exact"] >= .02
                and min(b["ci95"]["exact"][0], c["ci95"]["exact"][0]) > 0
                and no >= -.01 and b["holm_p"] < .05 and c["holm_p"] < .05
                and receipt["nonzero"] > 0 and receipt["matched_within_1pct"] >= .95 * receipt["nonzero"])


def run(args):
    torch.set_num_threads(2)
    data, donor, comps, weak, scopes, provenance = load(args.archive, args.weak_run)
    seen, history = earlier_inputs()
    out = args.out
    out.mkdir()
    random_nodes = controls(scopes, donor, comps)
    provenance.update(history=history, strengths=GRID, smoke=args.smoke, control_nodes=random_nodes)
    write(out / "provenance.json", provenance)
    terms = {k: operators(donor, comps, nodes) for k, nodes in scopes.items()}
    controls_ = {k: operators(donor, comps, nodes) for k, nodes in random_nodes.items()}
    torch.save({k: {slot: (op.v, op.u) for slot, op in bank.items()}
                for k, bank in {**terms, **{f"random_{k}": g for k, g in controls_.items()}}.items()},
               out / "operators.pt")
    sizes = (8, 8, 8, 8) if args.smoke else (512, 128, 2048, 256)
    discovery = corpus(data, *sizes[:2], "validation", 71_499_211 if not args.smoke else 731, seen)
    digests = {"discovery_inputs.npz": save_inputs(out / "discovery_inputs.npz", discovery)}
    choices, calibrations, results = {}, {}, {}
    for seed, actor in weak.items():
        base = checked_baseline(actor, discovery["tokens"], terms)
        rows, baseline, frozen, primary, norms, scales, raw = screen(
            actor, discovery, terms, controls_, base
        )
        choices[seed] = {"scopes": frozen, "primary": primary, "calibration": norms}
        calibrations[seed] = scales
        results[seed] = {"discovery": rows, "native_discovery": baseline}
        path = f"discovery-{seed}.npz"
        digests[path] = save_arrays(out / path, raw)
        print("discovery", seed, choices[seed]["primary"], frozen, flush=True)
    frozen = out / "frozen.json"
    write(frozen, {"choices": choices, "discovery_sha256": digests,
                   "provenance_sha256": sha256(out / "provenance.json"),
                   "operator_sha256": sha256(out / "operators.pt")})
    frozen.chmod(0o444)
    hold = corpus(reverse_heldout(data), *sizes[2:], "confirmation",
                  86_740_033 if not args.smoke else 991, seen)
    digests = {"confirmation_inputs.npz": save_inputs(out / "confirmation_inputs.npz", hold)}
    tests = []
    for seed, actor in weak.items():
        base = checked_baseline(actor, hold["tokens"], terms)
        raw = {"native": base}
        results[seed].update(confirmation={}, selection=choices[seed]["primary"],
                             native_confirmation={k: renamed(r) for k, r in scores(base, hold).items()})
        for name, setting in choices[seed]["scopes"].items():
            scale = calibrations[seed][name] if setting["variant"] == "normalized" else None
            outputs, norms = edit_pair(actor, hold["tokens"], terms[name], controls_[name],
                                       setting["lambda"], scale)
            shared, control = outputs["shared"], outputs["random"]
            row = {"setting": setting, "shared": compare(shared, base, base, hold),
                   "random": compare(control, base, base, hold),
                   "shared_vs_random": compare(shared, base, control, hold),
                   "norm_matching": match(norms)}
            results[seed]["confirmation"][name] = row
            if name == choices[seed]["primary"]["scope"]:
                tests.extend([row["shared"]["carry"], row["shared_vs_random"]["carry"]])
            raw.update({f"{name}_{k}": value for k, value in outputs.items()})
            raw.update({f"{name}_{k}_norm": value for k, value in norms.items()})
        path = f"confirmation-{seed}.npz"
        digests[path] = save_arrays(out / path, raw)
        receipt = provenance["weak"][seed]
        if (weights_signature(actor) != receipt["tensor_sha256"]
                or sha256(args.weak_run / receipt["weights"]) != receipt["weights_sha256"]):
            raise ValueError("A weak checkpoint changed")
        print("confirmation", seed, {k: v["shared"]["carry"]["difference"]["exact"]
                                     for k, v in results[seed]["confirmation"].items()}, flush=True)
    holm(tests)
    for row in results.values():
        row["success"] = success(row["confirmation"][row["selection"]["scope"]])
    original_predictions = native(donor, hold["tokens"], DEVICE)
    digests["reference.npz"] = save_arrays(out / "reference.npz", {"M4": original_predictions})
    write(out / "result.json", {
        "recipients": results, "reference": {k: renamed(r) for k, r in scores(original_predictions, hold).items()},
        "frozen_sha256": sha256(frozen), "confirmation_sha256": digests,
        "retention_passes": sum(row["success"] for row in results.values()), "lambda_zero_exact": True,
        "sizes": sizes, "smoke": args.smoke,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "weak-run", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
