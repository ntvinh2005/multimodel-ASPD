"""Frozen native interventions for a carry-by-transit factorial cube."""
from __future__ import annotations

from copy import copy

import numpy as np
import torch

from experiments.toy_completion_v1.core import frozen_gates
from experiments.toy_distributed_v1.intervene import Arm
from experiments.toy_shared_v1.edits import clean_coeff, donor_delta, run_edit, slots, unit_random
from experiments.toy_shared_v1.run import bank, direction_controls

from .cases import CELLS


def encoded(data, world, encoder, state, case):
    tokens = {k: data.tokens(*row) for k, row in case["cells"].items()}
    gates = {k: frozen_gates(world, encoder, state["S0"], tokens[k]) for k in CELLS}
    count = len(tokens[CELLS[0]])
    return tokens, gates, data.qpos(6), torch.ones(count, dtype=torch.long), torch.zeros(count, dtype=torch.long)


def view(cube, key):
    arm = copy(cube)
    for field in ("tokens", "gates", "inputs", "clean"):
        payload = getattr(cube, field)
        setattr(arm, field, {**payload, "ER": payload[key]})
    arm.reads = {}
    return arm


def bank_group(arm, group, other=None):
    return [slots(arm, [tuple(n[:3]) for n in group if n[3] == token], token, other or arm)
            for token in sorted({n[3] for n in group})]


def edits(arm, groups, donor):
    return tuple(bank(shape, donor_delta(arm, shape, donor)) for shape in groups)


def combo(arm, a, b, capture=None, clamp=()):
    return [run_edit(arm, inject=x, capture=capture, clamp=clamp) for x in ((), a, b, a + b)]


def contrast(values, orientation):
    base, a, b, both = values
    return orientation * (a - base - both + b)


def gate_edits(arm, shapes, donor):
    """Explicit gate-only control with unchanged native reads."""
    result = []
    for shape in shapes:
        updates = {}
        for matrix, slot in shape.items():
            site = arm.tap.site_of[matrix[1]]
            g = arm.gates[donor][site][:, slot.token, slot.ids].float()
            value = arm.inputs["ER"][matrix][:, slot.token].float() @ slot.v.T
            updates[matrix] = value * (g - slot.support.float())
        result.append(bank(shape, updates))
    return tuple(result)


def controls_for(arm, banks, associations, forbidden):
    effects = [[] for _ in range(3)]
    receipt = []
    for shape, delta, _ in banks:
        unrelated, random, record = direction_controls(shape, arm, associations, forbidden)
        receipt.append(record)
        for i, direction in enumerate((unrelated, random[0], unit_random(shape, 188713 + arm.tap.n))):
            effects[i].append(bank(shape, delta, direction))
    return [tuple(x) for x in effects], receipt


def quick(cube, a_plan, group, off):
    """Discovery-only response to a local arithmetic edit and interaction."""
    effects = []
    for bit in (0, 1):
        arm = view(cube, f"c{bit}s9")
        off_label = f"c{bit}s{off}"
        a = edits(arm, bank_group(arm, a_plan), f"c{1-bit}s9")
        b = edits(arm, bank_group(arm, group), off_label)
        scores = [x[0] for x in combo(arm, a, b)]
        orientation = 1 - 2 * bit
        outbit = int(off == 10)
        target = (2 * outbit - 1) * (scores[2] - scores[0])
        effects.append((float(contrast(scores, orientation).mean()), float(target.mean()))
                         if bit != outbit else (float(contrast(scores, orientation).mean()), None))
    return min(np.mean([i for i, _ in effects]), next(v for _, v in effects if v is not None))


def source_tests(cube, a_group, receiver):
    rows = {}
    for bit in (0, 1):
        key = f"c{bit}s9"
        arm = view(cube, key)
        A = bank_group(arm, a_group)
        R = bank_group(arm, receiver)[0]
        sign = 1 - 2 * bit
        donor = f"c{1-bit}s9"
        baseline = arm.score(arm.clean[key])
        target = edits(arm, A, donor)
        result, captures = run_edit(arm, inject=target, capture=R)
        cut, _ = run_edit(arm, inject=target, clamp=(bank(R, clean_coeff(arm, R)),))
        replay, _ = run_edit(arm, clamp=(bank(R, captures),))
        raw = dict(native=sign*(arm.score(arm.clean[donor])-baseline), transfer=sign*(result-baseline),
                   mediated=sign*(result-cut), replay=sign*(replay-baseline))
        for role in ("identity", "sum"):
            delta, _ = run_edit(arm, inject=edits(arm, A, f"{role}{bit}"))
            raw[role] = sign*(delta-baseline)
        gate, _ = run_edit(arm, inject=gate_edits(arm, A, donor))
        raw["gate_only"] = sign*(gate-baseline)
        for off in (8, 10):
            off_view = view(cube, f"c{bit}s{off}")
            shared = bank_group(arm, a_group, off_view)
            payload = edits(arm, shared, donor)
            moved, _ = run_edit(off_view, inject=payload)
            stayed, _ = run_edit(arm, inject=payload)
            raw[f"off{off}"] = sign*(moved-off_view.score(off_view.clean["ER"]))
            raw[f"matched_on{off}"] = sign*(stayed-baseline)
        rows[str(bit)] = raw
    return rows


def factorial(cube, a_group, b_group, receiver, relay, mid, off, associations, *, singles):
    outcomes, receipts = [], []
    forbidden = [tuple(n[:3]) for group in (a_group, b_group, receiver, relay, mid) for n in group]
    for bit in (0, 1):
        key = f"c{bit}s9"
        donor_off = f"c{bit}s{off}"
        arm, other = view(cube, key), view(cube, donor_off)
        A, B = bank_group(arm, a_group), bank_group(arm, b_group)
        R = bank_group(arm, receiver)[0]
        C = bank_group(arm, mid)[0] if mid else {}
        L = bank_group(arm, relay)[0] if relay else {}
        a, b = edits(arm, A, f"c{1-bit}s9"), edits(arm, B, donor_off)
        stop = bank(R, clean_coeff(arm, R))
        sign = 1 - 2 * bit
        raw_values = combo(arm, a, b, capture=R)
        values = [x for x, _ in raw_values]
        value0, val_a, val_b, val_ab = values
        cut = [x for x, _ in combo(arm, a, b, clamp=(stop,))]
        replay = [run_edit(arm, clamp=(bank(R, x),))[0] for _, x in raw_values]
        random = unit_random(R, 7111 + arm.tap.n)
        rand_replay = [run_edit(arm, clamp=(bank(R, x, random),))[0] for _, x in raw_values]
        oracle = [arm.score(cube.clean[t]) for t in (key, f"c{1-bit}s9", donor_off, f"c{1-bit}s{off}")]
        off_bit = int(off == 10)
        outsign = 2*off_bit-1
        # Reverse transplant changes only the proposed transit component group.
        rev, _ = run_edit(other, inject=edits(other, bank_group(other, b_group), key))
        identity, _ = run_edit(arm, inject=edits(arm, B, f"transit{bit}"))
        gate, _ = run_edit(arm, inject=gate_edits(arm, B, donor_off))
        variants, meta = controls_for(arm, b, associations, forbidden)
        controls = []
        for trial in variants:
            control = [x for x, _ in combo(arm, a, trial)]
            controls.append((outsign*(control[2]-control[0]), contrast(control, sign)))
        source_variants, source_meta = controls_for(arm, a, associations, forbidden)
        source_controls = [sign*(run_edit(arm, inject=trial)[0]-value0) for trial in source_variants]
        both_ablated, _ = run_edit(arm, lesion=tuple(bank(s) for s in (*A, *B, R)))
        a_ablated, _ = run_edit(arm, lesion=tuple(bank(s) for s in A))
        b_ablated, _ = run_edit(arm, lesion=tuple(bank(s) for s in B))
        norm_ablated, _ = run_edit(arm, lesion=tuple(bank(s, direction=unit_random(s, 42429))
                                                   for s in (*A, *B, R)))
        restored, _ = run_edit(arm, lesion=tuple(bank(s) for s in (*A, *B)),
                               clamp=(bank(R, clean_coeff(arm, R)),))
        scramble_restore, _ = run_edit(arm, lesion=tuple(bank(s) for s in (*A, *B)),
                                        clamp=(bank(R, clean_coeff(arm, R), random),))
        asc = sign*(val_a-value0)
        interact = contrast(values, sign)
        target = outsign*(val_b-value0)
        raw = dict(
            source=asc, off_source=sign*(val_ab-val_b), source_vs_irrelevant=asc-source_controls[0],
            source_vs_random=asc-source_controls[1], source_vs_norm=asc-source_controls[2],
            transit=target, rev_transit=-outsign*(rev-other.score(other.clean["ER"])),
            transit_sham=outsign*(identity-value0), transit_gate=outsign*(gate-value0),
            native_transit=outsign*(oracle[2]-oracle[0]),
            transit_vs_irrelevant=target-controls[0][0], transit_vs_random=target-controls[1][0],
            transit_vs_norm=target-controls[2][0], intersection=interact, native_intersection=contrast(oracle, sign),
            interaction_vs_irrelevant=interact-controls[0][1], interaction_vs_random=interact-controls[1][1],
            interaction_vs_norm=interact-controls[2][1], receiver_block=interact-contrast(cut, sign),
            receiver_replay=contrast(replay, sign), receiver_replay_control=contrast(rand_replay, sign),
            clean_joint_ablation=-sign*(value0-both_ablated), clean_joint_ablation_control=-sign*(value0-norm_ablated),
            clean_A_ablation=-sign*(value0-a_ablated), clean_B_ablation=-sign*(value0-b_ablated),
            clean_restore=-sign*(restored-scramble_restore),
            raw_cell0=value0, raw_cell_a=val_a, raw_cell_b=val_b, raw_cell_ab=val_ab,
            expected0=np.full_like(value0, bit), expected_a=np.full_like(value0, 1-bit),
            expected_b=np.full_like(value0, off_bit), expected_ab=np.full_like(value0, off_bit),
        )
        if C:
            c_trials = combo(arm, a, b, capture=C)
            c_cut = combo(arm, a, b, clamp=(bank(C, clean_coeff(arm, C)),))
            c_replay = [run_edit(arm, clamp=(bank(C, x),))[0] for _, x in c_trials]
            norm = unit_random(C, 8153 + arm.tap.n)
            c_norm = [run_edit(arm, clamp=(bank(C, x, norm),))[0] for _, x in c_trials]
            raw.update(mid_block=interact-contrast([s for s, _ in c_cut], sign),
                       mid_replay=contrast(c_replay, sign), mid_control=contrast(c_norm, sign))
        if L:
            trial = [run_edit(arm, clamp=(bank(R, x),), capture=L) for _, x in raw_values]
            base_l = clean_coeff(arm, L)
            block = [run_edit(arm, clamp=(bank(R, x), bank(L, base_l)))[0] for _, x in raw_values]
            relay_scores = [run_edit(arm, clamp=(bank(L, x),))[0] for _, x in trial]
            rnorm = unit_random(L, 19983 + arm.tap.n)
            relay_control = [run_edit(arm, clamp=(bank(L, x, rnorm),))[0] for _, x in trial]
            raw.update(relay_block=contrast([s for s, _ in trial], sign)-contrast(block, sign),
                       relay_replay=contrast(relay_scores, sign), relay_control=contrast(relay_control, sign))
        if singles:
            for item in receiver:
                cell = bank_group(arm, [item])[0]
                sp = combo(arm, a, b, capture=cell)
                sc = combo(arm, a, b, clamp=(bank(cell, clean_coeff(arm, cell)),))
                sr = [run_edit(arm, clamp=(bank(cell, x),))[0] for _, x in sp]
                raw[f"singleton_{item[2]}_block"] = interact - contrast([s for s, _ in sc], sign)
                raw[f"singleton_{item[2]}_replay"] = contrast(sr, sign)
            raw["receiver_group_interaction"] = raw["receiver_block"] - sum(
                val for key, val in raw.items() if key.startswith("singleton_") and key.endswith("_block"))
        # With injections restricted to V and K in the receiver's layer,
        # their first possible interaction is the native attention at that layer.
        layer = receiver[0][0]
        a_v = tuple(bank({j:s for j,s in sh.items() if j == (layer, "v_proj")},
                         {j:x for j,x in d.items() if j == (layer, "v_proj")}) for sh,d,_ in a)
        b_k = tuple(bank({j:s for j,s in sh.items() if j == (layer, "k_proj")},
                         {j:x for j,x in d.items() if j == (layer, "k_proj")}) for sh,d,_ in b)
        if any(sh for sh,_,_ in a_v) and any(sh for sh,_,_ in b_k):
            restricted = combo(arm, a_v, b_k, capture=R)
            candidates = [x for _, x in restricted]
            matrix = (layer, "o_proj")
            if matrix in R:
                interactions = (candidates[3][matrix] - candidates[1][matrix] -
                                candidates[2][matrix] + candidates[0][matrix])
                raw["attention_read_interaction_norm"] = interactions.norm(dim=-1).cpu().numpy()
            raw["attention_output_intersection"] = contrast([s for s, _ in restricted], sign)
            restricted_cut = combo(arm, a_v, b_k, clamp=(stop,))
            raw["attention_receiver_block"] = raw["attention_output_intersection"] - contrast(
                [s for s, _ in restricted_cut], sign)
            controls = tuple(bank(sh,d,unit_random(sh, 27343+arm.tap.n)) for sh,d,_ in b_k)
            randomized = combo(arm, a_v, controls)
            raw["attention_control"] = raw["attention_output_intersection"] - contrast([s for s,_ in randomized],sign)
        outcomes.append(raw)
        receipts.append(dict(transit=meta, source=source_meta))
    return outcomes, receipts


def operator_receipt(cube, group, base, donor):
    arm = view(cube, base)
    output = []
    for shape in bank_group(arm, group):
        deltas = donor_delta(arm, shape, donor)
        for matrix, slot in shape.items():
            clean = slot.read(arm.inputs["ER"][matrix])
            native = arm.inputs["ER"][matrix][:, slot.token].float()
            for i, feature in enumerate(slot.ids):
                output.append(dict(model=cube.tap.n, layer=matrix[0], matrix=matrix[1], component=feature,
                                   token=slot.token, active_rate=float(slot.support.float()[:, i].mean()),
                                   input_rms=float(native.square().mean().sqrt()),
                                   coefficient_rms=float(clean[:, i].square().mean().sqrt()),
                                   write_delta_rms=float(deltas[matrix][:, i].square().mean().sqrt()
                                                         * slot.u[i].norm())))
    return output


def make_cube(model, world, components, encoding):
    tokens, gates, *args = encoding
    base = "c0s9"
    return Arm(world.taps[model], components, {**tokens, "ER":tokens[base]}, {**gates, "ER":gates[base]}, *args)


def native_interaction(cube, receiver, off):
    """Hold receiver coefficients fixed across real arithmetic states, then replay them."""
    keys = ("c0s9", "c1s9", f"c0s{off}", f"c1s{off}")
    base = view(cube, keys[0])
    common_gate = {k: torch.stack([cube.gates[key][k] for key in keys]).all(0)
                   for k in base.gates["ER"]}
    base.gates["ER"] = common_gate
    shape = bank_group(base, receiver)[0]
    levels = [clean_coeff(view(cube,key), shape) for key in keys]
    frozen, replays, controls = [], [], []
    norm = unit_random(shape, 71783 + cube.tap.n)
    for key, coefficients in zip(keys, levels, strict=True):
        actual = view(cube, key)
        frozen.append(run_edit(actual, clamp=(bank(shape, levels[0]),))[0])
        replays.append(run_edit(base, clamp=(bank(shape, coefficients),))[0])
        controls.append(run_edit(base, clamp=(bank(shape, coefficients, norm),))[0])
    native = contrast([cube.score(cube.clean[key]) for key in keys], 1)
    return dict(natural_interaction=native, natural_receiver_block=native-contrast(frozen,1),
                natural_receiver_replay=contrast(replays,1), natural_replay_control=contrast(controls,1))
