"""Factorial multi-position interventions under one frozen recipient gate set."""

from __future__ import annotations

import itertools

import numpy as np
import torch

from experiments.toy_completion_v1.core import frozen_gates
from experiments.toy_distributed_v1.intervene import Arm
from experiments.toy_mechanism_v1.edits import bank_group, controls_for
from experiments.toy_mechanism_v1.routing import score_and_digit
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank

from .local import forward, transfers

CONFIGURATIONS = list(itertools.product((0, 1), repeat=3))


def build_arm(data, world, enc, state, comps, model, case):
    tokens = {name: data.tokens(*v) for name, v in case["cells"].items()}
    gates = {"ER": frozen_gates(world, enc, state["S0"], tokens["ER"])}
    n = len(tokens["ER"])
    return Arm(
        world.taps[model],
        comps,
        tokens,
        gates,
        data.qpos(6),
        torch.ones(n, dtype=torch.long),
        torch.zeros(n, dtype=torch.long),
    )


def readout(arm, config, capture=None, *, ordered=False):
    base_score = arm.score
    arm.score = lambda logits: score_and_digit(arm, logits)
    try:
        outcome, recorded = forward(arm, config, ordered=ordered, capture=capture)
    finally:
        arm.score = base_score
    return outcome[:, 0], outcome[:, 1].astype(int), recorded


def controls(effect, sign):
    return sign * (effect[(1, 0, 0)] - effect[(0, 0, 0)] - effect[(1, 1, 1)] + effect[(0, 1, 1)])


def test_motif(arm, path, frozen, case, association, *, mode="additive"):
    i, j, off_i, off_j = case["motif"]
    bits = case["bit"].numpy()
    sign = 1 - 2 * bits
    ordered = mode != "additive"
    a = transfers(arm, bank_group(arm, path["A"]), "EC", ordered)
    operator_groups = []
    groups = [a]
    joint_groups = [a]
    for digit, off, cell in ((i, off_i, "X"), (j, off_j, "Y")):
        plan = frozen[str(digit)]
        include_payload = off == 10 or (mode == "kill_content" and digit == j)
        nodes = plan["keys"] + (plan["generate"] if include_payload else [])
        operator_groups += nodes
        shapes = bank_group(arm, nodes)
        groups.append(transfers(arm, shapes, cell, ordered))
        joint_groups.append(transfers(arm, shapes, "XY", ordered))
    receiver = bank_group(arm, path["receiver"])[0]
    relay = bank_group(arm, path["relay"])[0] if path["relay"] else {}
    baseline = clean_coeff(arm, receiver)
    norm = unit_random(receiver, 129701)

    def groups_for(config):
        return joint_groups if mode == "joint_donor" and config[1:] == (1, 1) else groups

    outcome, preds, observed, native_cmp = {}, {}, {}, {}
    for config in CONFIGURATIONS:
        physical = tuple(
            piece
            for use, group in zip(config, groups_for(config), strict=True)
            if use
            for piece in group
        )
        predicted, exact, state = readout(arm, physical, capture=receiver, ordered=ordered)
        outcome[config], preds[config], observed[config] = predicted, exact, state
        ca, cb, cc = config
        target = (
            np.full_like(bits, int(off_j == 10))
            if cc
            else (np.full_like(bits, int(off_i == 10)) if cb else (1 - bits if ca else bits))
        )
        native_cmp[config] = (exact == target).astype(float)

    keep = ((0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1))
    clamped, replay, null_replay, relays, relayed_block = {}, {}, {}, {}, {}
    replacements = []
    control_ids = []
    for group in groups_for((0, 1, 1))[1:]:
        seq, ids = controls_for(
            arm,
            group,
            association,
            [tuple(n[:3]) for n in (path["A"] + operator_groups + path["receiver"])],
        )
        replacements.append(seq)
        control_ids.append(ids)
    null_routes = [{} for _ in range(3)]
    for config in keep:
        ca, cb, cc = config
        intervention = tuple(
            piece
            for use, group in zip(config, groups_for(config), strict=True)
            if use
            for piece in group
        )
        clamped[config] = forward(
            arm, intervention, ordered=ordered, downstream=(bank(receiver, baseline),)
        )[0]
        payload = observed[config]
        replay[config], reads = run_edit(arm, clamp=(bank(receiver, payload),), capture=relay)
        null_replay[config] = run_edit(arm, clamp=(bank(receiver, payload, norm),))[0]
        if relay:
            relays[config] = run_edit(arm, clamp=(bank(relay, reads),))[0]
            relayed_block[config] = run_edit(
                arm, clamp=(bank(receiver, payload), bank(relay, clean_coeff(arm, relay)))
            )[0]
        for k in range(3):
            modified = (
                (a if ca else ())
                + (replacements[0][k] if cb else ())
                + (replacements[1][k] if cc else ())
            )
            null_routes[k][config] = forward(arm, modified, ordered=ordered)[0]

    native_gap = sign * (
        arm.score(arm.clean["EC"])
        - arm.score(arm.clean["ER"])
        - arm.score(arm.clean["XYC"])
        + arm.score(arm.clean["XY"])
    )
    effect = controls(outcome, sign)
    direct = sign * (outcome[(1, 0, 0)] - outcome[(0, 0, 0)])
    residual = sign * (outcome[(1, 1, 1)] - outcome[(0, 1, 1)])
    mediated = effect - controls(clamped, sign)
    resp = controls(replay, sign)
    bound = dict(
        transfer=effect - 0.10 * native_gap,
        blocked=mediated - 0.20 * effect,
        leakage=0.25 * direct - np.abs(residual),
        replay=resp,
        replay_control=resp - controls(null_replay, sign),
    )
    raw = dict(
        native=native_gap,
        interaction=effect,
        source=direct,
        residual=residual,
        receiver_block=mediated,
        receiver_replay=resp,
    )
    for label, control in zip(("irrelevant", "learned", "norm"), null_routes, strict=True):
        bound[label] = effect - controls(control, sign)
        raw[f"control_{label}"] = controls(control, sign)
    if relay:
        raw["relay_replay"] = controls(relays, sign)
        raw["relay_block"] = resp - controls(relayed_block, sign)
        bound["mlp_replay"] = raw["relay_replay"]
        bound["mlp_block"] = raw["relay_block"] - 0.20 * resp

    bs = draws(bits)
    criteria = {k: summary(v, bs) for k, v in bound.items()}
    exact = {"".join(map(str, k)): summary(v, bs) for k, v in native_cmp.items()}
    by_carry = {
        str(bit): {
            "".join(map(str, k)): summary(v[bits == bit], draws(bits[bits == bit]))
            for k, v in native_cmp.items()
        }
        for bit in (0, 1)
    }
    stats = {k: summary(v, bs) for k, v in raw.items()}
    passed = all(v["ci95"][0] > 0 for v in criteria.values()) and all(
        v["mean"] >= 0.95 for state in by_carry.values() for v in state.values()
    )
    return dict(
        motif=case["motif"],
        mode=mode,
        complete=passed,
        exact=exact,
        exact_by_carry=by_carry,
        effects=stats,
        checks=criteria,
        operator_groups=operator_groups,
        control_ids=control_ids,
        raw=dict(
            effects=raw,
            checks=bound,
            exact={"".join(map(str, k)): v for k, v in native_cmp.items()},
            prediction={"".join(map(str, k)): v for k, v in preds.items()},
        ),
    )
