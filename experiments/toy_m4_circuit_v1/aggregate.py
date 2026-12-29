"""Finite component and physical-stage tests of the M4 four-transit computation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import sequence_edge
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.edits import bank_group, controls_for, encoded, make_cube
from experiments.toy_mechanism_v1.run import ranks
from experiments.toy_mechanism_v1.stats import draws, summary
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank
from experiments.toy_split_carry_v1.global_probe import build_arm
from experiments.toy_split_carry_v1.local import forward, transfers

from .common import PREVIOUS, STUDY, Q, inputs_and_plan, physical, probe, write
from .digit3 import case_inputs
from .states import carry, configurations, contexts, sample


def routes(arm, path, plans, states, *, mode="both", source=True, ordered=True):
    output = {}
    if source:
        output[1] = transfers(arm, bank_group(arm, path["A"]), "EC", ordered)
    for digit, state in enumerate(states, 2):
        if state == 9:
            continue
        group = plans[str(digit)]
        include = mode == "both" or (mode == "generate_only" and state == 10)
        items = group["keys"] + (group["generate"] if include else [])
        output[digit] = transfers(arm, bank_group(arm, items), f"T{digit}", ordered)
    return output


def flatten(banks, omit=()):
    return tuple(piece for digit, group in banks.items() if digit not in omit for piece in group)


def replay_projection(arm, captured, sites):
    values = {
        matrix: [(token, captured[matrix, token]) for token in tokens]
        for matrix, tokens in sites.items()
    }
    return run_edit(probe(arm, replace=values))[0]


def finite_context(cube, path, relay, plans, digit):
    # Edge nomination is restricted to previously nominated operators at the exact anchor.
    selection = plans[str(digit)]
    candidates = {tuple(n) for n in selection["keys"] + selection["generate"]}
    primary = []
    for off in (8, 10):
        _, known = ranks(cube, path["R"], [11 - digit], off)
        selected = [e for n, e in known.items() if n in candidates]
        for name in ("k_proj", "v_proj"):
            edges = sorted(
                (e for e in selected if e["source"][1] == name), key=lambda e: -e["rank"]
            )
            primary.extend(dict(**e, digit=digit, off=off) for e in edges[:1])
    if digit == 5:
        _, known = ranks(cube, relay, [Q], 10)
        selected = [e for n, e in known.items() if n in set(map(tuple, path["R"]))]
        primary.extend(
            dict(**e, digit=digit, off=10) for e in sorted(selected, key=lambda e: -e["rank"])[:3]
        )
    return primary


def measure_context(arm, edges, states):
    results = {}
    for edge in edges:
        digit, off = edge["digit"], edge["off"]
        if states[digit - 2] != off:
            continue
        a, b = edge["source"], edge["target"]
        result = sequence_edge(
            arm.tap,
            arm.comps,
            arm.gates["ER"],
            tuple(a[:2]),
            tuple(b[:2]),
            a[2],
            b[2],
            arm.tokens["ER"],
            b[3],
            source_positions=[a[3]],
        )
        key = f"{digit}:{off}:{a}:{b}"
        results[key] = dict(
            edge=edge,
            finite=result["finite_effect"],
            equation27=result["first_order_context"],
        )
    return results


def measure(arm, native, path, plans, case, association, *, detailed):
    states = case["states"]
    route = routes(arm, path, plans, states)
    combined = flatten(route)
    native_receiver = bank_group(native, path["R"])[0]
    r = bank_group(arm, path["R"])[0]
    relay = bank_group(arm, path["relay"])[0]
    o = {(1, "o_proj"): [Q]}
    all_kv = {(1, p): list(range(Q + 1)) for p in ("k_proj", "v_proj")}
    local_kv = {matrix: [11 - digit for digit in sorted(route)] for matrix in all_kv}
    recorder = probe(arm, {**all_kv, **o})
    edit, response = forward(recorder, combined, capture=r, ordered=True)
    captured = recorder.tap.values
    original_o, original = physical(arm, "ER", o)
    reference = probe(arm)
    result = {
        "recipient": original,
        "native_no_source": physical(arm, "J0", {})[1],
        "native": physical(arm, "J1", {})[1],
        "component_joint": edit,
        "joint_without_source": forward(reference, flatten(route, (1,)), ordered=True)[0],
        "whole_attention_block": forward(probe(arm, replace=original_o), combined, ordered=True)[0],
        "whole_attention_replay": replay_projection(arm, captured, o),
        "all_kv_replay": replay_projection(arm, captured, all_kv),
        "local_kv_replay": replay_projection(arm, captured, local_kv),
        "keys_downstream": replay_projection(
            arm, captured, {(1, "k_proj"): local_kv[(1, "k_proj")]}
        ),
        "values_downstream": replay_projection(
            arm, captured, {(1, "v_proj"): local_kv[(1, "v_proj")]}
        ),
    }
    if not detailed:
        return result, {}, {}
    for mode in ("keys_only", "generate_only"):
        result[mode] = forward(
            reference, flatten(routes(arm, path, plans, states, mode=mode)), ordered=True
        )[0]

    receiver = bank(r, response)
    reread = bank(r, clean_coeff(arm, r))
    result["receiver_block"] = forward(reference, combined, ordered=True, downstream=(reread,))[0]
    result["receiver_replay"], relay_reads = run_edit(reference, clamp=(receiver,), capture=relay)
    result["relay_replay"] = run_edit(reference, clamp=(bank(relay, relay_reads),))[0]
    result["relay_block"] = run_edit(
        reference, clamp=(receiver, bank(relay, clean_coeff(arm, relay)))
    )[0]
    result["receiver_norm_replay"] = run_edit(
        reference, clamp=(bank(r, response, unit_random(r, 38603)),)
    )[0]

    decisive = next((digit for digit in range(5, 1, -1) if states[digit - 2] != 9), 1)
    criterion = plans[str(decisive)] if decisive != 1 else {}
    generator = (
        criterion.get("keys", []) + criterion.get("generate", []) if criterion else path["A"]
    )
    shapes = bank_group(native, generator)
    lesion = tuple(bank(shape) for shape in shapes)
    actual = probe(native)
    result["native_lesion"], lost_receiver = run_edit(
        actual, lesion=lesion, capture=native_receiver
    )
    result["native_receiver_restore"] = run_edit(
        actual, lesion=lesion, clamp=(bank(native_receiver, clean_coeff(native, native_receiver)),)
    )[0]
    result["native_receiver_lesion_replay"] = run_edit(
        actual, clamp=(bank(native_receiver, lost_receiver),)
    )[0]
    null, ids = controls_for(
        native, lesion, association, [tuple(n[:3]) for n in generator + path["R"]]
    )
    # controls_for returns norm-scaled write directions. Lesions compute the live delta.
    for name, control in zip(("irrelevant", "learned", "norm"), null, strict=True):
        result["native_lesion_" + name] = run_edit(actual, lesion=control)[0]
    result["native_receiver_norm_restore"] = run_edit(
        actual,
        lesion=lesion,
        clamp=(
            bank(
                native_receiver,
                clean_coeff(native, native_receiver),
                unit_random(native_receiver, 483911),
            ),
        ),
    )[0]

    # Compare the independently switched lower and higher signals while all other branch edits
    # in this tuple remain fixed. A same-class pair is retained as an arithmetic control.
    interactions = {}
    lower = next((digit for digit in range(decisive - 1, 1, -1) if states[digit - 2] != 9), 1)
    if lower > 1:
        choices = {"00": (lower, decisive), "10": (decisive,), "01": (lower,), "11": ()}
        full, blocked, exact = {}, {}, {}
        for code, omit in choices.items():
            staged = flatten(route, omit)
            full[code] = (
                result["component_joint"]
                if code == "11"
                else forward(reference, staged, ordered=True)[0]
            )
            blocked[code] = (
                result["receiver_block"]
                if code == "11"
                else forward(reference, staged, ordered=True, downstream=(reread,))[0]
            )
            active = [9 if digit in omit else value for digit, value in enumerate(states, 2)]
            target = carry(case["carry"], active)
            exact[code] = (full[code][:, 1] == target).astype(float)
        lo_state, hi_state = states[lower - 2], states[decisive - 2]
        sign = 1 if lo_state == 10 else -1

        def precedence(out):
            low_only = sign * (out["10"][:, 0] - out["00"][:, 0])
            low_joint = sign * (out["11"][:, 0] - out["01"][:, 0])
            return low_only, low_joint, low_only - low_joint

        low_only, low_joint, interaction = precedence(full)
        mediation = interaction - precedence(blocked)[2]
        interactions[str(lower)] = dict(
            lower=lo_state,
            higher=hi_state,
            low_digit=lower,
            high_digit=decisive,
            lower_effect=low_only,
            retained_effect=low_joint,
            precedence=interaction,
            receiver_mediated=mediation,
            exact=exact,
        )
    return result, dict(decisive=decisive, precedence=interactions), ids


def bootstrap_outputs(rows, values):
    all_names = [k for k in values[0] if not k.startswith("pair")]
    codes = np.repeat([r["carry"] for r in rows], [len(r["input_ids"]) for r in rows])
    actual = np.repeat(
        [carry(r["carry"], r["states"]) for r in rows], [len(r["input_ids"]) for r in rows]
    )
    reference = np.repeat([1 - r["carry"] for r in rows], [len(r["input_ids"]) for r in rows])
    banks = {key: np.concatenate([v[key] for v in values]) for key in all_names}
    sign = 2 * actual - 1
    change = actual != reference
    estimates = {}
    for k, observed in banks.items():
        estimates[k] = dict(
            accuracy=summary((observed[:, 1] == actual).astype(float), draws(codes)),
            shift=summary(
                (sign * (observed[:, 0] - banks["recipient"][:, 0]))[change], draws(codes[change])
            ),
        )

    def signed(y, x):
        return sign * (banks[y][:, 0] - banks[x][:, 0])

    component = signed("component_joint", "recipient")
    native = signed("native", "recipient")
    checks = {
        "component_over_native_tenth": (component - 0.10 * native)[change],
        "attention_block_fraction": (
            signed("component_joint", "whole_attention_block") - 0.20 * component
        )[change],
        "attention_replay": signed("whole_attention_replay", "recipient")[change],
    }
    if "receiver_block" in banks:
        receiver = signed("receiver_replay", "recipient")
        loss = signed("native", "native_lesion")
        restore = signed("native_receiver_restore", "native_lesion")
        checks.update(
            receiver_block_fraction=(
                signed("component_joint", "receiver_block") - 0.20 * component
            )[change],
            receiver_replay=receiver[change],
            receiver_control=signed("receiver_replay", "receiver_norm_replay")[change],
            relay_block_fraction=(signed("receiver_replay", "relay_block") - 0.20 * receiver)[
                change
            ],
            relay_replay=signed("relay_replay", "recipient")[change],
            native_lesion=loss,
            native_restore_fraction=restore - 0.20 * loss,
            native_restore_control=signed(
                "native_receiver_restore", "native_receiver_norm_restore"
            ),
            native_lesion_irrelevant=signed("native_lesion_irrelevant", "native_lesion"),
            native_lesion_random_learned=signed("native_lesion_learned", "native_lesion"),
            native_lesion_norm=signed("native_lesion_norm", "native_lesion"),
        )
    intervals = {
        k: summary(v, draws(codes if len(v) == len(codes) else codes[change]))
        for k, v in checks.items()
    }
    effect_fraction = float(component[change].mean() / native[change].mean())
    return dict(
        estimates=estimates,
        checks=intervals,
        component_effect_fraction=effect_fraction,
        exact_contexts=contexts(rows, values),
    )


def summarize_precedence(comparisons):
    groups = {}
    for case, row in comparisons:
        for entry in row["precedence"].values():
            key = tuple(entry[k] for k in ("low_digit", "high_digit", "lower", "higher"))
            groups.setdefault(key, []).append((case, entry))
    output = []
    for key, entries in sorted(groups.items()):
        which = np.concatenate([np.full(len(entry["precedence"]), bit) for bit, entry in entries])
        draw = draws(which)
        scores = {
            field: summary(np.concatenate([e[field] for _, e in entries]), draw)
            for field in ("lower_effect", "retained_effect", "precedence", "receiver_mediated")
        }
        exact = {
            code: summary(np.concatenate([e["exact"][code] for _, e in entries]), draw)
            for code in ("00", "10", "01", "11")
        }
        output.append(dict(pair=key, n=len(which), effects=scores, exact=exact))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "out", "digit3"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--locals", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, assoc, _, meta = load_setup(a)
    import data

    seen, hashes, baseline, _ = inputs_and_plan()
    d3 = load_json(a.digit3 / "result.json")
    assert d3["manifest"]["checkpoint_sha256"] == meta["checkpoint_sha256"]
    assert d3["manifest"]["smoke"] == a.smoke
    path, plans = baseline["path"], baseline["plans"]
    if d3["generation"]["supported"]:
        plans["3"] = d3["decision"]["selected"]
    for folder, observed in [(a.digit3, d3)] + (
        [(a.locals, load_json(a.locals / "result.json"))] if a.locals else []
    ):
        input_file = folder / "inputs.json"
        assert sha256(input_file) == observed["manifest"]["inputs_sha256"]
        hashes[str(input_file)] = sha256(input_file)
        seen.update(
            i for row in load_json(input_file) for values in row["input_ids"] for i in values
        )
        if folder == a.locals and observed["source_supported"]:
            path["A"] = observed["selected_source"]
    # Receiver candidates are the fixed archived attention group and its previous extensions.
    ref = load_json(PREVIOUS / "summary.json")
    query = [n for r in ref["branch_readout"] if r["supported"] for n in r["selector"]["group"]]
    path["R"] = [
        list(n)
        for n in sorted(set(map(tuple, path["receiver"] + [n for n in query if n[1] == "o_proj"])))
    ]
    a.out.mkdir(parents=True, exist_ok=False)
    discovery, edges = [], []
    for digit in range(2, 6):
        case = case_inputs(data, digit, 8 if a.smoke else 24, "discovery", 9317951 + digit, seen)
        cube = make_cube(4, world, comps, encoded(data, world, enc, state, case))
        edges += finite_context(cube, path, path["relay"], plans, digit)
        discovery.append(case)
    plan_path = a.out / "plan.json"
    write(
        plan_path,
        dict(
            path=path,
            plans=plans,
            edges=edges,
            digit3_supported=d3["generation"]["supported"],
            protocol_sha256=sha256(STUDY / "GLOBAL.md"),
        ),
    )
    plan_path.chmod(0o444)
    write(a.out / "discovery_inputs.json", discovery)
    configs = (
        configurations()
        if not a.smoke
        else [
            (0, (9, 9, 9, 9)),
            (1, (9, 9, 9, 9)),
            (0, (10, 9, 8, 9)),
            (1, (8, 10, 10, 8)),
            (1, (9, 9, 9, 8)),
            (0, (10, 9, 9, 10)),
        ]
    )
    cases, values, edge_rows, pair_rows = [], [], {}, []
    for index, (bit, pattern) in enumerate(configs):
        case = sample(
            data, bit, pattern, 4 if a.smoke else 16, "confirmation", 1240109 + index, seen
        )
        seen.update(i for r in case["input_ids"] for i in r)
        arm = build_arm(data, world, enc, state, comps, 4, case)
        paired = {"cells": {**case["cells"], "ER": case["cells"]["J1"]}}
        native = build_arm(data, world, enc, state, comps, 4, paired)
        row, comparisons, controls = measure(
            arm, native, path, plans, case, assoc["carry_propagation"], detailed=True
        )
        # Isolated higher generate/kill and mixed-order contexts verify the selected finite edges.
        off_positions = [p for p, s in enumerate(pattern, 2) if s != 9]
        if len(off_positions) == 1 or pattern in (
            (10, 9, 8, 9),
            (8, 9, 10, 9),
            (9, 10, 9, 8),
            (9, 8, 9, 10),
        ):
            measured = measure_context(native, edges, pattern)
            for key, entry in measured.items():
                if key not in edge_rows:
                    edge_rows[key] = dict(edge=entry["edge"], contexts=[])
                edge_rows[key]["contexts"].append(
                    dict(
                        bit=bit,
                        states=pattern,
                        finite=entry["finite"],
                        equation27=entry["equation27"],
                    )
                )
        values.append(row)
        pair_rows.append((bit, comparisons))
        cases.append(case)
        write(
            a.out / f"cell_{index:03d}.json",
            dict(
                outputs=row,
                mediation=comparisons,
                controls=controls,
            ),
        )
        if index % 9 == 0 or index + 1 == len(configs):
            print("global", index + 1, "/", len(configs), flush=True)
    outputs = bootstrap_outputs(cases, values)
    outputs["precedence_pairs"] = summarize_precedence(pair_rows)
    inputs = a.out / "inputs.json"
    write(inputs, cases)
    write(a.out / "edges.json", edge_rows)
    meta.update(
        smoke=a.smoke,
        plan_sha256=sha256(plan_path),
        inputs_sha256=sha256(inputs),
        discovery_sha256=sha256(a.out / "discovery_inputs.json"),
        prior_inputs=hashes,
    )
    write(
        a.out / "result.json",
        dict(
            manifest=meta,
            **outputs,
            aggregation_supported=(
                all(
                    r["exact"]["component_joint"] / r["n"] >= 0.95
                    for r in outputs["exact_contexts"]
                )
                and all(v["ci95"][0] > 0 for v in outputs["checks"].values())
            ),
        ),
    )
    print("global edits", outputs["estimates"]["component_joint"], flush=True)


if __name__ == "__main__":
    main()
