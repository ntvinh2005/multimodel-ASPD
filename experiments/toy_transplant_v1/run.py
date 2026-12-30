"""Run three lineages, freeze discovery choices, then evaluate held-out arithmetic."""
from __future__ import annotations

import argparse
from hashlib import sha256 as tensor_digest
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.metrics import native_report, paired
from experiments.toy_amplify_v1.run import BATCH, corpus, predict, prior
from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import case_id
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_cross_model_v1.selection import distinct
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_mechanism_v1.cases import cubes

from .donor import calibrate_controls, faithfulness, late_models, reference, validate_roles
from .edit import alignment, apply, operators
from .train import SEEDS, operand_keys, train_one

GRID = (0., .25, .5, 1.)
HISTORICAL = Path("experiments/toy_amplify_v1/results/raw")
NATIVE_GAIN = .02
NO_CARRY_TOL = .01


def setup(archive):
    checkpoint, roles, provenance = reference(archive)
    pipeline, _ = legacy_modules(archive / "code")
    data, model = pipeline.taskdef.data, pipeline.M
    spec = model.population(str(archive / "runs/nat_v1"))[4]
    specs = {11 + idx: {k: v for k, v in spec.items() if k not in ("measured", "source")} | {"seed": seed}
             for idx, seed in enumerate(SEEDS)}
    return checkpoint, roles, provenance, pipeline, data, model, specs


def reserved_cases(data):
    seen, historical, _ = prior()
    for path in (HISTORICAL / "discovery_arrays.npz", HISTORICAL / "confirmation_arrays.npz"):
        historical[str(path)] = sha256(path)
        with np.load(path, allow_pickle=False) as saved:
            operands = torch.from_numpy(saved["operands"]).long()
            for d, e in zip(*operands.unbind(-1), strict=True):
                seen.add(case_id(d, e))
    monitor = corpus(data, 256, "discovery", 33319, seen)
    screen = corpus(data, 512, "discovery", 33323, seen)
    calibration = corpus(data, 128, "discovery", 33329, seen)
    factorial = cubes(data, 64, 5, "discovery", 33331, seen, shams=False)
    keys = [operand_keys(*torch.from_numpy(c["operands"]).long().unbind(-1))
            for c in (monitor, screen, calibration)]
    keys += [operand_keys(*operands) for operands in factorial["cells"].values()]
    seen.update(x for ids in factorial["input_ids"] for x in ids)
    return (monitor, screen, calibration), factorial, torch.cat(keys).unique(), seen, historical


def save_data(path, case, **extra):
    np.savez_compressed(path, **{k: v for k, v in case.items() if k != "tokens"},
                        tokens=case["tokens"].numpy(), **extra)


def save_operators(path, arms):
    torch.save([{slot: {name: (t.detach().cpu() if t is not None else None)
                        for name, t in vars(op).items()} for slot, op in bank.items()}
                if bank is not None else None for bank in arms], path)


def reverse_heldout(data):
    values = {k: getattr(data, k) for k in ("tokens", "labels", "variables", "by_position")}
    return SimpleNamespace(**values, in_split=lambda d, e, split:
        data.in_split(d, e, split) & data.in_split(e, d, split))


def checkpoint_file(out, owner, specs, row, folder):
    snapshot = out / f"seed-{specs[owner]['seed']}" / f"step-{row['step']:06d}.pt"
    state = torch.load(snapshot, map_location="cpu", weights_only=True)
    if state["step"] != row["step"] or state["spec"] != specs[owner]:
        raise ValueError("Checkpoint lineage mismatch")
    path = folder / f"model_{owner:02d}.pt"
    torch.save(state["model"], path)
    return {"trajectory_checkpoint": str(snapshot.relative_to(out)), "trajectory_sha256": sha256(snapshot),
            "weights": str(path.relative_to(out)), "weights_sha256": sha256(path), "step": state["step"]}


def native(tap, inputs, device):
    return np.concatenate([predict(tap.run(x.to(device))[0]) for x in inputs.split(BATCH)])


def weights_signature(tap):
    signature = tensor_digest()
    for key, value in tap.net.state_dict().items():
        signature.update(key.encode())
        signature.update(value.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy())
    return signature.hexdigest()


def score(pred, case, mask):
    return native_report(pred[mask], case["truth"][mask], case["prop"][mask], case["units"][mask])


def reports(pred, case):
    groups = {name: case["category"] == i for i, name in enumerate(STRATA)}
    groups["carry"] = case["category"] != 0
    return {k: score(pred, case, m) for k, m in groups.items()}


def arm(tap, terms, x, strength, device, budgets=None):
    preds, norms = [], {}
    offset = 0
    for tokens in x.split(BATCH):
        quota = None if budgets is None else {k: u[offset:offset + len(tokens)].to(device) for k, u in budgets.items()}
        logits, batch = apply(tap, tokens.to(device), terms, strength, quota)
        offset += len(tokens)
        preds.append(predict(logits))
        for key, n in batch.items():
            norms.setdefault(key, []).append(n.cpu())
    return np.concatenate(preds), {k: torch.cat(v) for k, v in norms.items()}


def qualify(validation, reconstruction):
    modes = list(validation.values())
    def documented(mode, roles, links):
        return all(mode["roles"][r]["validated"] for r in roles) and all(
            mode["finite_links"][edge]["validated"] for edge in links)
    base = ("sender",)
    sender = reconstruction["eligible"] and all(documented(m, base, ("sender_to_receiver",)) for m in modes)
    connected = sender and all(documented(m, ("sender", "propagation", "receiver", "relay"),
                         ("sender_to_receiver", "propagation_to_receiver", "receiver_to_relay")) for m in modes)
    return {"sender": sender, "connected": connected}


def choose(screen, eligible, baseline):
    considered = [r for r in screen if r["lambda"] > 0 and (not any(eligible.values()) or eligible[r["scope"]])]
    safe = [r for r in considered if r["no_carry"] >= baseline["no_carry"]["metrics"]["exact"] - NO_CARRY_TOL]
    return max(safe or considered, key=lambda r: (r["carry"], r["no_carry"], -r["lambda"],
                                                r["scope"] == "sender", not r["aligned"]))


def screen_lineage(weak, strong, comps, device, discovery, calibration, role_sets, eligible):
    tokens = discovery["tokens"]
    base = native(weak, tokens, device)
    clean = reports(base, discovery)
    outputs = {}
    nominees = {k: operators(strong, comps, v) for k, v in role_sets.items()}
    scored = []
    for scope, terms in nominees.items():
        # Check all batches with the standard entry point. No donor is needed by the hook.
        for x in tokens.split(BATCH):
            x = x.to(device)
            zero, _ = apply(weak, x, terms, 0.)
            if not torch.equal(zero, weak.run(x)[0]):
                raise ValueError("A zero-dose hook changed native logits")
        for strength in GRID:
            pred = base.copy() if strength == 0 else arm(weak, terms, tokens, strength, device)[0]
            outputs[f"{scope}_{strength}"] = pred
            metrics = reports(pred, discovery)
            scored.append({"scope": scope, "lambda": strength, "aligned": False,
                           "carry": metrics["carry"]["metrics"]["exact"],
                           "no_carry": metrics["no_carry"]["metrics"]["exact"], "cohorts": metrics})
    direct = choose(scored, eligible, clean)
    scope, dose = direct["scope"], direct["lambda"]
    enable_align = (direct["carry"] < clean["carry"]["metrics"]["exact"] + NATIVE_GAIN
                    or direct["no_carry"] < clean["no_carry"]["metrics"]["exact"] - NO_CARRY_TOL)
    terms, coords = alignment(weak, strong, calibration["tokens"][:512].to(device), nominees[scope],
                              enabled=enable_align)
    aligned_terms = None
    if any(x["aligned"] for x in coords.values()):
        pred, _ = arm(weak, terms, tokens, dose, device)
        outputs[f"aligned_{scope}_{dose}"] = pred
        metrics = reports(pred, discovery)
        scored.append({"scope": scope, "lambda": dose, "aligned": True,
                       "carry": metrics["carry"]["metrics"]["exact"],
                       "no_carry": metrics["no_carry"]["metrics"]["exact"], "cohorts": metrics})
        aligned_terms = terms
    chosen_scope = direct["scope"]
    plan = {k: direct[k] for k in ("scope", "lambda", "aligned")}
    random_ids, local_ids = calibrate_controls(
        strong, comps, role_sets[chosen_scope], calibration["tokens"][:256].to(device), 7771 + strong.n,
        forbidden_nodes=distinct(*role_sets.values()))
    return {"selection": plan, "screen": scored, "baseline": clean, "alignment": coords,
            "aligned_followup": aligned_terms is not None,
            "random_ids": random_ids, "local_ids": local_ids,
            "operator_ids": role_sets[chosen_scope], "zero_logits_equal": True}, (
                nominees[chosen_scope], operators(strong, comps, random_ids),
                operators(strong, comps, local_ids), aligned_terms), outputs


def grouped_metrics(case, edited, weak, comparison):
    region = {s: case["category"] == i for i, s in enumerate(STRATA)}
    region["carry"] = case["category"] != 0
    return {key: paired(edited[m], weak[m], comparison[m], case["truth"][m],
                        case["prop"][m], case["units"][m], case["category"][m]) for key, m in region.items()}


def confirm(recipient, donor, selected, terms, case, device):
    strength = selected["lambda"]
    raw = {"weak": native(recipient, case["tokens"], device)}
    raw["shared"], target = arm(recipient, terms[0], case["tokens"], strength, device)
    matched = {}
    for name, bank in zip(("random", "local"), terms[1:], strict=True):
        raw[name], matched[name] = arm(recipient, bank, case["tokens"], strength, device, target)
    raw["strong"] = native(donor, case["tokens"], device)
    comparisons = {name: grouped_metrics(case, v, raw["weak"], raw["weak"]) for name, v in raw.items()}
    comparisons["shared_vs_random"] = grouped_metrics(case, raw["shared"], raw["weak"], raw["random"])
    comparisons["shared_vs_local"] = grouped_metrics(case, raw["shared"], raw["weak"], raw["local"])
    arrays = {f"prediction_{name}": v for name, v in raw.items()}
    matches = {}
    for arm_name, slots in {"shared": target, **matched}.items():
        arrays.update({f"norm_{arm_name}_{l}_{m}_{pos}": a.numpy() for (l, m, pos), a in slots.items()})
        if arm_name == "shared":
            continue
        a, b = torch.stack(list(target.values())), torch.stack([slots[j] for j in target])
        valid = a > 1e-9
        matches[arm_name] = {"nonzero_slots": int(valid.sum()),
                             "within_1pct": int((valid & ((a-b).abs() <= .01 * a)).sum()),
                             "zero_control_with_nonzero_target": int((valid & (b <= 1e-9)).sum())}
    return {"comparisons": comparisons, "norm_matching": matches}, arrays


def success(row):
    if "confirmation" not in row:
        return False
    c = row["confirmation"]["comparisons"]
    carry, no_carry, control = c["shared"]["carry"], c["shared"]["no_carry"], c["shared_vs_random"]["carry"]
    return bool(row["eligibility"][row["design"]["selection"]["scope"]]
                and carry["difference"]["exact"] >= NATIVE_GAIN and carry["ci95"]["exact"][0] > 0
                and no_carry["ci95"]["exact"][0] >= -NO_CARRY_TOL
                and control["ci95"]["exact"][0] > 0
                and row["confirmation"]["norm_matching"]["random"]["nonzero_slots"] > 0
                and row["confirmation"]["norm_matching"]["random"]["within_1pct"]
                    >= .95 * row["confirmation"]["norm_matching"]["random"]["nonzero_slots"])


def run(archive, out):
    job = os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Run requires the authorized one-B200 allocation")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    checkpoint, roles, provenance, pipeline, data, model, specs = setup(archive)
    out.mkdir()
    (monitor, screen, calibration), role_cases, reserved, seen, history = reserved_cases(data)
    for name, case in (("monitor", monitor), ("discovery", screen), ("calibration", calibration)):
        save_data(out / f"{name}_inputs.npz", case)
    write(out / "donor_factorial.json", role_cases)
    write(out / "provenance.json", {**provenance, "job": job, "specs": specs, "roles": roles, "history": history,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
        "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL.md"))})
    rows = {}
    for owner, spec in specs.items():
        rows[owner] = train_one(model, data, spec, monitor, reserved, out / f"seed-{spec['seed']}", device)
        write(out / "checkpoint_selections.json", rows)
    selected_strong = {n: specs[n] for n in rows if rows[n]["strong"] is not None}
    selected_weak = {n: specs[n] for n in rows if rows[n]["weak"] is not None and n in selected_strong}
    for side, selection in (("strong", selected_strong), ("weak", selected_weak)):
        (out / side).mkdir()
        write(out / side / "population.json", selection)
        for n in selection:
            rows[n][side + "_receipt"] = checkpoint_file(out, n, specs, rows[n][side], out / side)
    write(out / "checkpoint_selections.json", rows)
    terms = {}
    if selected_strong:
        p, st, world, enc, dec, comps = late_models(archive, checkpoint, out / "strong", device, reserved, out)
        weak_world = pipeline.World(str(out / "weak"), device, site_mode=world.site_mode) if selected_weak else None
        scopes = {"sender": roles["sender"], "connected": distinct(*roles.values())}
        for n in selected_strong:
            donor = world.taps[n]
            evidence = validate_roles(donor, comps, world, enc, st, data, role_cases, roles, 77191 + n)
            receipt = faithfulness(p, world, enc, st, dec, comps, n, calibration["tokens"][512:768].to(device), roles)
            eligible = qualify(evidence, receipt)
            rows[n].update(donor_validation=evidence, faithfulness=receipt, eligibility=eligible)
            write(out / f"donor-{n}.json", rows[n])
            if n not in selected_weak:
                continue
            weak = weak_world.taps[n]
            before = weights_signature(weak)
            design, operators_by_arm, raw = screen_lineage(weak, donor, comps, device, screen, calibration, scopes, eligible)
            if weights_signature(weak) != before:
                raise ValueError("Recipient weights changed during discovery")
            design["recipient_tensor_sha256"] = before
            rows[n]["design"] = design
            terms[n] = operators_by_arm
            bank_path = out / f"interventions-{n}.pt"
            save_operators(bank_path, operators_by_arm)
            design["operator_bundle_sha256"] = sha256(bank_path)
            save_data(out / f"discovery-{n}.npz", screen, **raw)
            write(out / f"discovery-{n}.json", rows[n])
    # Existing archives and all scoring choices are committed to disk before confirmation is sampled.
    write(out / "frozen.json", {"rows": rows, "roles": roles, "strengths": GRID, "minimum_gain": NATIVE_GAIN,
                                "no_carry_tolerance": NO_CARRY_TOL, "min_trajectories": 2})
    if terms:
        held = corpus(reverse_heldout(data), 2048, "confirmation", 33343, seen)
        save_data(out / "confirmation_inputs.npz", held)
        for n, selected in terms.items():
            row = rows[n]
            row["confirmation"], arrays = confirm(weak_world.taps[n], world.taps[n], row["design"]["selection"],
                                                   selected[:3], held, device)
            save_data(out / f"confirmation-{n}.npz", held, **arrays)
            row["success"] = success(row)
            if selected[3] is not None:
                followup, payload = confirm(weak_world.taps[n], world.taps[n], row["design"]["selection"],
                                            (selected[3], *selected[1:3]), held, device)
                row["alignment_confirmation"] = followup
                row["alignment_success"] = success({**row, "confirmation": followup})
                save_data(out / f"alignment-{n}.npz", held, **payload)
            if weights_signature(weak_world.taps[n]) != row["design"]["recipient_tensor_sha256"]:
                raise ValueError("Recipient weights changed during confirmation")
            row["recipient_weights_verified"] = True
            write(out / f"confirmation-{n}.json", row)
    for owner, row in rows.items():
        for arm_name in ("weak", "strong"):
            r = row.get(arm_name + "_receipt")
            if r and sha256(out / r["weights"]) != r["weights_sha256"]:
                raise ValueError(f"Native checkpoint file mutated for {owner}")
    positive = sum(r.get("success", False) for r in rows.values())
    write(out / "result.json", {"status": "MEASURED" if terms else "CHECKPOINTS_ONLY", "job": job, "rows": rows,
                                "replications": positive, "criterion_met": positive >= 2,
                                "lineages_confirmed": len(terms),
                                "frozen_sha256": sha256(out / "frozen.json")})


def preflight(archive, out):
    checkpoint, roles, hashes, pipeline, data, _, specs = setup(archive)
    population = archive / "runs/nat_v1"
    tap = pipeline.Tap(4, str(population), torch.device("cpu"), pipeline.M.population(str(population))[4],
                       site_mode="four_site_out")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    workflow = SimpleNamespace(taps={4: tap})
    components = pipeline.Comps(workflow, state["args"]["C"])
    components.load_state_dict({k: v for k, v in state["comps"].items() if k.startswith(("V.4|", "U.4|", "b.4|"))})
    terms = operators(tap, components, distinct(*roles.values()))
    operands = torch.tensor([[1, 0, 6, 5, 4], [9, 8, 6, 1, 0]])
    tokens = data.tokens(operands, operands.flip(1))
    clean, _ = apply(tap, tokens, terms, 0.)
    _, writes = apply(tap, tokens, terms, .25)
    if not torch.equal(clean, tap.run(tokens)[0]) or not writes or not all(torch.isfinite(x).all() for x in writes.values()):
        raise ValueError("The archived static projection smoke failed")
    write(out, {"status": "PREFLIGHT_PASS", "historical_operator_smoke": True, "specs": specs, "roles": roles,
                "archive": hashes, "gate_initial_models": state["S0"],
                "bias": "one matrix bias in full reconstruction, no per-component bias"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    opts = parser.parse_args()
    (preflight if opts.preflight else run)(opts.archive, opts.out)
