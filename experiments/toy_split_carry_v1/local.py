"""Test routing keys separately from operand-local generate candidates."""

from __future__ import annotations

import numpy as np

from experiments.toy_mechanism_v1.edits import (
    bank_group,
    controls_for,
    edits,
    gate_edits,
    view,
)
from experiments.toy_mechanism_v1.routing import score_and_digit
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank


def candidates(path, digit):
    context = path["positions"][str(digit)]
    layer = path["receiver"][0][0]
    token = 11 - digit
    original = context["local"]["group"]
    key = [n for n in original if n[:2] == [layer, "k_proj"] and n[3] == token]
    value = [n for n in original if n[:2] == [layer, "v_proj"] and n[3] == token]
    others = [n for n in original if n[1] != "k_proj"]
    all_values = [
        n
        for p in context["candidates"]
        for n in p["group"]
        if n[:2] == [layer, "v_proj"] and n[3] == token
    ]
    proposals = [value, list(dict.fromkeys(map(tuple, all_values)))[:12], others]
    proposals = [list(map(list, g)) for g in proposals if g]
    return key, [g for i, g in enumerate(proposals) if g not in proposals[:i]]


def native(arm):
    return arm.score(arm.clean["ER"])


def counterfactual(arm, injections, **kwargs):
    return run_edit(arm, inject=injections, **kwargs)[0]


def correct(arm, injections, digit, ordered=False):
    original = arm.score
    arm.score = lambda logits: score_and_digit(arm, logits)
    try:
        z, _ = forward(arm, injections, ordered=ordered)
    finally:
        arm.score = original
    return (z[:, 1] == digit).astype(float)


def transfers(arm, shapes, donor, ordered):
    if not ordered:
        return edits(arm, shapes, donor)
    return tuple(
        bank(shape, {j: s.read(arm.inputs[donor][j]) for j, s in shape.items()}) for shape in shapes
    )


def forward(arm, banks, *, ordered, capture=None, downstream=(), extra=()):
    if ordered:
        return run_edit(arm, inject=extra, clamp=banks + downstream, capture=capture)
    return run_edit(arm, inject=banks + extra, clamp=downstream, capture=capture)


def generation(cube, keys, generate, path, association=None, *, ordered=False):
    ref, actual = view(cube, "c0s9"), view(cube, "c0s10")
    R = bank_group(ref, path["receiver"])[0]
    L = bank_group(ref, path["relay"])[0] if path["relay"] else {}
    P = bank_group(ref, keys)
    G = bank_group(ref, generate)

    def apply(arm, banks, **kwargs):
        return forward(arm, banks, ordered=ordered, **kwargs)

    p = transfers(ref, P, "c0s10", ordered)
    g = transfers(ref, G, "c0s10", ordered)
    key_only = apply(ref, p)[0]
    value_only = apply(ref, g)[0]
    joint, payload = apply(ref, p + g, capture=R)
    actual_g = bank_group(actual, generate)
    loss, _ = run_edit(actual, lesion=tuple(bank(s) for s in actual_g))
    target = joint - key_only
    v = dict(
        key_only=key_only - native(ref),
        value_only=value_only - native(ref),
        joint=joint - native(ref),
        generate_increment=target,
        native_increment=native(actual) - native(ref),
        lesion_loss=native(actual) - loss,
        inferred_margin=joint,
        native_gen_margin=native(actual),
    )
    if association is None:
        return v, {}
    actual_r = bank_group(actual, path["receiver"])[0]
    lesion_banks = tuple(bank(s) for s in actual_g)
    matched_lesion = run_edit(
        actual, lesion=tuple(bank(s, direction=unit_random(s, 28701)) for s in actual_g)
    )[0]
    rescue = run_edit(
        actual, lesion=lesion_banks, clamp=(bank(actual_r, clean_coeff(actual, actual_r)),)
    )[0]
    matched_rescue = run_edit(
        actual,
        lesion=lesion_banks,
        clamp=(bank(actual_r, clean_coeff(actual, actual_r), unit_random(actual_r, 27820)),),
    )[0]
    v.update(
        lesion_matched=matched_lesion - loss,
        lesion_restore=rescue - loss,
        lesion_restore_control=rescue - matched_rescue,
    )
    gate_only = apply(ref, p, extra=gate_edits(ref, G, "c0s10"))[0]
    identity = apply(ref, p + transfers(ref, G, "transit0", ordered))[0]
    true_identity = apply(actual, transfers(actual, actual_g, "gen_identity", ordered))[0]
    true_high = apply(actual, transfers(actual, actual_g, "gen_high", ordered))[0]
    higher = p + transfers(ref, G, "gen_high", ordered)
    high = apply(ref, higher)[0]
    cut, _ = apply(ref, p + g, downstream=(bank(R, clean_coeff(ref, R)),))
    key_cut, _ = apply(ref, p, downstream=(bank(R, clean_coeff(ref, R)),))
    _, key_payload = apply(ref, p, capture=R)
    replay, features = run_edit(ref, clamp=(bank(R, payload),), capture=L)
    key_replay, feature_key = run_edit(ref, clamp=(bank(R, key_payload),), capture=L)
    rn = unit_random(R, 189702)
    rand_replay, _ = run_edit(ref, clamp=(bank(R, payload, rn),))
    rand_key, _ = run_edit(ref, clamp=(bank(R, key_payload, rn),))
    rivals, controls = controls_for(ref, g, association, [tuple(n[:3]) for n in keys + generate])
    bounds = [apply(ref, p + t)[0] - key_only for t in rivals]
    v.update(
        sham_same_sum=identity - key_only,
        gate_only=gate_only - key_only,
        gen_identity=true_identity - native(actual),
        gen_same_class=true_high - native(actual),
        higher_generation=high - key_only,
        higher_digit=correct(ref, higher, 1, ordered),
        combined_digit=correct(ref, p + g, 1, ordered),
        receiver_block=target - (cut - key_cut),
        receiver_replay=replay - key_replay,
        expected_replay_control=rand_replay - rand_key,
        irrelevant_control=bounds[0],
        learned_control=bounds[1],
        norm_control=bounds[2],
    )
    if L:
        delivered = run_edit(ref, clamp=(bank(L, features),))[0]
        compare = run_edit(ref, clamp=(bank(L, feature_key),))[0]
        v["mlp_replay"] = delivered - compare
    for label, coeff in (("kill", "c0s8"), ("keep", "c0s9")):
        a = view(cube, coeff)
        removed = tuple(bank(s) for s in bank_group(a, generate))
        v["loss_" + label] = native(a) - run_edit(a, lesion=removed)[0]
    return v, controls


def propagation(cube, keys, off, receiver, association):
    roots = [view(cube, f"c{i}s9") for i in (0, 1)]
    shapes = bank_group(roots[0], keys, roots[1])
    patch = edits(roots[0], shapes, f"c0s{off}")
    base = [native(arm) for arm in roots]
    out = [counterfactual(arm, patch) for arm in roots]
    actual = [view(cube, f"c{i}s{off}") for i in (0, 1)]
    upper = [native(a) for a in actual]
    rev = [
        counterfactual(a, edits(a, bank_group(a, keys), f"c{i}s9")) for i, a in enumerate(actual)
    ]
    restored = []
    for arm in roots:
        R = bank_group(arm, receiver)[0]
        after, values = run_edit(arm, inject=patch, capture=R)
        cut, _ = run_edit(arm, inject=patch, clamp=(bank(R, clean_coeff(arm, R)),))
        re, _ = run_edit(arm, clamp=(bank(R, values),))
        restored.append((after - cut, re - native(arm)))
    gap = base[1] - base[0]
    effect = gap - (out[1] - out[0])
    forbidden = [tuple(n[:3]) for n in keys + receiver]
    rand, receipts = controls_for(roots[0], patch, association, forbidden)
    controls = []
    for group in rand:
        contrasts = [counterfactual(a, group) for a in roots]
        controls.append(gap - (contrasts[1] - contrasts[0]))
    same = edits(roots[0], shapes, "transit0")
    sham = [counterfactual(a, same) for a in roots]
    gate = gate_edits(roots[0], shapes, f"c0s{off}")
    gate_values = [counterfactual(a, gate) for a in roots]
    return dict(
        native=gap - (upper[1] - upper[0]),
        suppressed=effect,
        residual=out[1] - out[0],
        source_direction_0=out[0] - base[0],
        source_direction_1=base[1] - out[1],
        reverse=(rev[1] - rev[0]) - (upper[1] - upper[0]),
        same_sum=gap - (sham[1] - sham[0]),
        gate_only=gap - (gate_values[1] - gate_values[0]),
        blocked=restored[0][0] - restored[1][0],
        replay=restored[0][1] - restored[1][1],
        irrelevance=controls[0],
        learned=controls[1],
        norm=controls[2],
        key_only_bit0=correct(roots[0], patch, 0),
        key_only_bit1=correct(roots[1], patch, 0),
    ), receipts


def selects_group(cube, path, digit):
    keys, variants = candidates(path, digit)
    assert keys and variants
    scored = []
    for group in variants:
        v, _ = generation(cube, keys, group, path)
        scale = min(v["generate_increment"].mean(), 2 * v["lesion_loss"].mean(), v["joint"].mean())
        scored.append(
            dict(
                group=group,
                score=float(scale),
                transfer=float(v["generate_increment"].mean()),
                lesion=float(v["lesion_loss"].mean()),
            )
        )
    winner = max(scored, key=lambda q: q["score"])
    return dict(keys=keys, generate=winner["group"], provenance=scored)


def confirm(cube, path, selection, case, association, *, ordered=False, propagate_group=None):
    mask = case["source_changed_d"].numpy()
    bootstrap = draws(mask)
    keys, group = selection["keys"], selection["generate"]
    v, controls_g = generation(cube, keys, group, path, association, ordered=ordered)
    route = keys if propagate_group is None else propagate_group
    p, controls_p = {}, {}
    for off in (8, 10):
        metrics, receipt = propagation(cube, route, off, path["receiver"], association)
        x = metrics["suppressed"]
        bounds = dict(
            suppression=x - 0.10 * metrics["native"],
            leakage=0.25 * x - np.abs(metrics["residual"]),
            identity=0.25 * x - np.abs(metrics["same_sum"]),
            gate=0.25 * x - np.abs(metrics["gate_only"]),
            reverse=metrics["reverse"],
            block=metrics["blocked"] - 0.20 * x,
            replay=metrics["replay"],
            irrelevant=x - metrics["irrelevance"],
            learned=x - metrics["learned"],
            random=x - metrics["norm"],
        )
        intervals = {k: summary(a, bootstrap) for k, a in bounds.items()}
        p[off] = dict(
            supported=all(x["ci95"][0] > 0 for x in intervals.values()),
            checks=intervals,
            estimates={k: summary(a, bootstrap) for k, a in metrics.items()},
            raw=metrics,
        )
        controls_p[off] = receipt
    increment = v["generate_increment"]
    g = dict(
        transfer=increment - 0.10 * v["native_increment"],
        necessity=v["lesion_loss"] - 0.10 * v["native_increment"],
        necessity_specific=v["lesion_loss"] - np.abs(v["loss_kill"]),
        necessity_matched=v["lesion_matched"],
        lesion_restored=v["lesion_restore"] - 0.20 * v["lesion_loss"],
        lesion_restore_control=v["lesion_restore_control"],
        same_sum=0.25 * increment - np.abs(v["sham_same_sum"]),
        gate=increment - np.abs(v["gate_only"]),
        irrelevant=increment - v["irrelevant_control"],
        learned=increment - v["learned_control"],
        norm=increment - v["norm_control"],
        receiver=v["receiver_block"] - 0.20 * increment,
        replay=v["receiver_replay"] - v["expected_replay_control"],
    )
    bounds = {k: summary(a, bootstrap) for k, a in g.items()}
    coverage = {}
    for source, key in (("gen_identity", "gen_identity"), ("gen_high", "gen_same_class")):
        available = case[source + "_available"].numpy().astype(bool)
        coverage[source] = int(available.sum())
        if available.sum() >= 12:
            bs = draws(mask[available])
            bounds[source] = summary((0.25 * increment - np.abs(v[key]))[available], bs)
            if source == "gen_high":
                bounds["higher_transfer"] = summary(
                    (v["higher_generation"] - 0.10 * v["native_increment"])[available], bs
                )
    path_checks = {"receiver", "replay", "lesion_restored", "lesion_restore_control"}
    generation_role = (
        all(v["ci95"][0] > 0 for k, v in bounds.items() if k not in path_checks)
        and min(coverage.values()) >= 12
        and float(v["combined_digit"].mean()) >= 0.95
    )
    relay_connected = all(bounds[k]["ci95"][0] > 0 for k in path_checks)
    return dict(
        propagate=p,
        generate=dict(
            generation_role=generation_role,
            receiver_connected=relay_connected,
            supported=(
                all(x["ci95"][0] > 0 for x in bounds.values())
                and min(coverage.values()) >= 12
                and float(v["combined_digit"].mean()) >= 0.95
            ),
            checks=bounds,
            coverage=coverage,
            estimates={k: summary(a, bootstrap) for k, a in v.items()},
            raw=v,
        ),
        controls={"propagate": controls_p, "generate": controls_g},
    )
