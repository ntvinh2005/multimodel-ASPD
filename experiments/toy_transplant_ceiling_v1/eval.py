"""Paired arithmetic outcomes and finite path omission and replay."""
import numpy as np
import torch

from experiments.toy_amplify_v1.cases import STRATA
from experiments.toy_amplify_v1.metrics import paired
from experiments.toy_amplify_v1.run import predict
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_transplant_verification_v1.run import CELLS, interactions

from .engine import BATCH

EDGES = (("sender", "receiver"), ("transit", "receiver"), ("receiver", "relay"))


def margin(logits):
    return logits[..., 1] - logits[..., 0]


def brief(pred, case):
    values = pred["digits"] if isinstance(pred, dict) else pred
    ok = (values == case["truth"]).all(axis=-1)
    is_carry = case["category"] > 0
    return {"carry": float(ok[is_carry].mean()), "no_carry": float(ok[~is_carry].mean())}


def stratified(case, all_scores, contrasts):
    cat = case["category"]
    out = {}
    native = all_scores["native"]["digits"]
    for first, second in contrasts:
        slices = {name: cat == i for i, name in enumerate(STRATA)}
        slices["carry"] = cat > 0
        groups = {}
        for name, keep in slices.items():
            args = [x[keep] for x in (all_scores[first]["digits"], native, all_scores[second]["digits"],
                                    case["truth"], case["prop"], case["dependent"], cat)]
            groups[name] = paired(*args)
        out[f"{first}_vs_{second}"] = groups
    return out


def factorial(case, scores, focus):
    boot = draws(case["orientation"], seed=462713)
    truth = case["truth"][:, :, 0]
    plain = {k: v["digits"][..., 0] for k, v in scores.items()}
    ok = {k: v == truth for k, v in plain.items()}
    effects = {k: interactions(margin(v["overflow"])) for k, v in scores.items()}
    false = {k: (v[:, [0,1,3]] == 1).mean(1) for k, v in plain.items()}
    arms = {k: {"cells": {cell: {"n": len(truth),
                                "correct": int(ok[k][:, i].sum()),
                                "predicted_1": int((plain[k][:, i] == 1).sum()),
                                "accuracy": summary(ok[k][:, i], boot),
                                "margin": summary(margin(scores[k]["overflow"])[:, i], boot)}
                           for i,cell in enumerate(CELLS)},
                "false_generation": summary(false[k], boot),
                "interaction": {j: summary(v, boot) for j,v in effects[k].items()}}
            for k in scores}
    comparisons = {k: {"true_propagation": summary(ok[focus][:, 4].astype(float)-ok[k][:, 4], boot),
                        "false_carry_sum9": summary((plain[focus][:, 1] == 1).astype(float)
                                                   -(plain[k][:, 1] == 1), boot),
                        "interaction": {j: summary(effects[focus][j]-effects[k][j], boot) for j in ("8","10")}}
                   for k in scores if k != focus}
    return {"arms": arms, "contrasts": comparisons}


def diagnosed(case, scores):
    y = case["truth"]
    ok = {k: v["digits"] == y for k,v in scores.items()}
    reference = brief(scores["previous_static"], case)["carry"]
    carry = case["category"] > 0
    capable = {k: {"exact": brief(v, case), "digit_accuracy": ok[k][carry].mean(0).tolist(),
                   "overflow_only_ceiling": float(ok[k][carry, 1:].all(1).mean())}
               for k,v in scores.items()}
    native = ok["native"][carry]
    rescued = False
    for result in ok.values():
        rescued = rescued | result[carry].all(1)
    return {"arms": capable, "reference": reference,
            "native_first_digit_only_error": int((~native[:, 0] & native[:, 1:].all(1)).sum()),
            "native_has_nonoverflow_error": int((~native[:, 1:].all(1)).sum()),
            "oracle_choice_among_tested_arms": float(rescued.mean()),
            "carry_cases": int(carry.sum())}


@torch.no_grad()
def causal(runtime, case, plan, full):
    captured = {}
    multi = plan.scope.startswith("multi")
    used = runtime.template(plan, "circuit")
    group_slots = {group: [s for s in used if runtime.role(s) == group]
                   for group in ("sender","transit","receiver","relay")}
    def save(key, value):
        captured.setdefault(key, []).append(value)
    for start in range(0, len(case["tokens"]), BATCH):
        ids = case["tokens"][start:start+BATCH]
        _, _, xy = runtime.actor.run(ids, want_xy=True)
        _, budget = runtime.reference(ids, multi)
        gates = runtime.gates(ids, plan, xy)
        main, writes = runtime.inject(ids, plan, "circuit", budget, gates, record=True)
        expected = full["overflow"].reshape(-1, main.shape[-1])[start:start+len(ids)]
        assert np.array_equal(main[:, 12].numpy(), expected)
        omitted = {}
        for g in group_slots:
            alt_gate = runtime.gates(ids, plan, xy, blocked=g) if plan.gate == "routed" else gates
            omitted[g] = runtime.inject(ids, plan, "circuit", budget, alt_gate, omit=g, record=True)
            logits, _ = omitted[g]
            save(f"omit_{g}_digits", predict(logits))
            save(f"omit_{g}_margin", margin(logits[:, 12]).numpy())
        for parent, child in EDGES:
            if not group_slots[parent] or not group_slots[child]:
                continue
            less, child_after = omitted[parent]
            # Replace the tested parent with its independently fitted matched operator group.
            _, random_write = runtime.inject(ids, plan, "circuit", budget, gates, parent_control=parent,
                                             control_budget=writes, record=True)
            child_replay = {k: writes[k] for k in group_slots[child]}
            og = runtime.gates(ids, plan, xy, blocked=parent) if plan.gate == "routed" else gates
            fixed, _ = runtime.inject(ids, plan, "circuit", budget, og, omit=parent, replay=child_replay)
            natural = torch.stack([(writes[k]-child_after[k]).square().sum(-1)
                                   for k in group_slots[child]]).sum(0).sqrt()
            random = torch.stack([(random_write[k]-child_after[k]).square().sum(-1)
                                  for k in group_slots[child]]).sum(0).sqrt()
            tag = f"{parent}_to_{child}"
            save(f"{tag}_above_random", (natural-random).numpy())
            save(f"{tag}_replay", margin((fixed-less)[:, 12]).numpy())
        if plan.gate == "routed":
            for channel in ("sender", "transit"):
                neutral = runtime.gates(ids, plan, xy, blocked=channel)
                alt, _ = runtime.inject(ids, plan, "circuit", budget, neutral)
                save(f"blocked_{channel}_message", margin((main-alt)[:, 12]).numpy())
    shape = case["truth"].shape[:-1]
    raw = {k: np.concatenate(v).reshape(*shape, -1) for k,v in captured.items()}
    return causal_summary(raw, case, full, group_slots), raw


def causal_summary(raw, case, full, group_slots):
    boot = draws(case["orientation"], seed=401399)
    results = {"omissions": {}, "replay": {}, "message_blocking": {},
               "overflow_reinsertion_bit_exact": True}
    target = case["truth"][:, 4, 0]
    for group, slots in group_slots.items():
        removed = raw[f"omit_{group}_digits"][:, 4, 0]
        gain = (full["digits"][:, 4, 0] == target).astype(float) - (removed == target)
        results["omissions"][group] = {"sites": len(slots), "correct_target_after": int((removed == target).sum()),
            "loss_in_target_accuracy": summary(gain, boot),
            "interaction": {k: summary(v, boot) for k,v in interactions(
                margin(full["overflow"])-raw[f"omit_{group}_margin"][..., 0]).items()}}
    for parent, child in EDGES:
        tag = f"{parent}_to_{child}"
        if f"{tag}_replay" in raw:
            results["replay"][tag] = {"write_change_above_random": summary(raw[f"{tag}_above_random"][:, 4, 0], boot),
                "interaction": {k: summary(v, boot) for k,v in interactions(raw[f"{tag}_replay"][..., 0]).items()}}
    for channel in ("sender", "transit"):
        key = f"blocked_{channel}_message"
        if key in raw:
            results["message_blocking"][channel] = {k: summary(v, boot)
                for k,v in interactions(raw[key][..., 0]).items()}
    return results


@torch.no_grad()
def budget_audit(runtime, case, plan, banks):
    if plan.scope == "none":
        return {}
    rows = {a: {"nonzero_expected": 0, "within_1pct": 0, "above_1pct": 0,
                "actual_norm_sum": 0., "expected_norm_sum": 0.} for a in banks}
    for ids in case["tokens"].split(BATCH):
        _, _, xy = runtime.actor.run(ids, want_xy=True)
        _, norms = runtime.reference(ids, plan.scope.startswith("multi"))
        gates = runtime.gates(ids, plan, xy)
        for a in banks:
            _, writes = runtime.inject(ids, plan, a, norms, gates, record=True)
            for slot, update in writes.items():
                role = runtime.role(slot)
                weight = plan.strength*(plan.relay if role == "relay" else 1.)
                if role in ("receiver", "relay"):
                    weight = weight*gates[slot[-1]][:, 0]
                ref = weight*norms[slot]
                got = update.norm(dim=-1)
                nonzero = ref > 1e-8
                row = rows[a]
                row["actual_norm_sum"] += float(got.double().sum())
                row["expected_norm_sum"] += float(ref.double().sum())
                row["nonzero_expected"] += int(nonzero.sum())
                row["within_1pct"] += int((nonzero & ((got-ref).abs() <= .01*ref)).sum())
                row["above_1pct"] += int((got > ref*1.01+1e-8).sum())
    return rows
