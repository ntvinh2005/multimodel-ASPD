"""Diagnose one bounded component revision for the worst global precedence cells."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.edits import bank_group
from experiments.toy_split_carry_v1.global_probe import build_arm
from experiments.toy_split_carry_v1.local import forward, transfers

from .aggregate import bootstrap_outputs, flatten, measure, routes, summarize_precedence
from .common import STUDY, inputs_and_plan, physical, probe, write
from .states import carry, sample


def alternatives(plans):
    """At most three recurring earlier-confirmed peer IDs per local K/V projection."""
    direct = {
        key: {**value, "generate": [n for n in value["generate"] if n[:2] == [1, "v_proj"]]}
        for key, value in plans.items()
    }
    extended = {}
    for digit, local in plans.items():
        group = {}
        for tag, matrix in (("keys", "k_proj"), ("generate", "v_proj")):
            seen = {tuple(n[:3]) for n in local[tag]}
            scores = Counter(
                tuple(n[:3])
                for k, r in plans.items()
                if k != digit
                for n in r[tag]
                if n[:2] == [1, matrix]
            )
            added = sorted(
                [n for n, v in scores.items() if v >= 2 and n not in seen],
                key=lambda n: (-scores[n], n),
            )[:3]
            group[tag] = local[tag] + [[*n, 11 - int(digit)] for n in added]
        extended[digit] = {**local, **group}
    return dict(original=plans, local_KV=direct, peers=extended)


def finite_diagnostics(arm, path, plans, states, matrices):
    reference = probe(arm)
    joint = {1: transfers(arm, bank_group(arm, path["A"]), "J1", True)}
    for digit, state in enumerate(states, 2):
        if state == 9:
            continue
        groups = plans[str(digit)]
        joint[digit] = transfers(
            arm, bank_group(arm, groups["keys"] + groups["generate"]), "J1", True
        )
    output = dict(joint_native_coefficients=forward(reference, flatten(joint), ordered=True)[0])
    edited = [10] + [11 - k for k, value in enumerate(states, 2) if value != 9]
    e_positions = list(range(6, 11))
    decisive = next((11 - k for k in range(5, 1, -1) if states[k - 2] != 9), 10)
    for name, keys, values in (
        ("native_K_at_E", e_positions, []),
        ("native_V_at_E", [], e_positions),
        ("native_KV_at_E", e_positions, e_positions),
        ("native_KV_edited", edited, edited),
        ("native_KV_decisive", [decisive], [decisive]),
    ):
        sites = {
            matrix: token for matrix, token in zip(matrices, (keys, values), strict=True) if token
        }
        donor, _ = physical(arm, "J1", sites)
        output[name] = forward(probe(arm, replace=donor), (), ordered=True)[0]
    return output


def rank(records):
    if not records:
        return (0, 0)
    hits = [int((scores[:, 1] == target).sum()) for scores, target in records]
    return min(hits), sum(hits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "digit3", "local", "global", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--local-residual", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, assoc, _, manifest = load_setup(a)
    import data

    seen, hashes, _, _ = inputs_and_plan()
    original = vars(a)["global"]
    prior = load_json(original / "result.json")
    for folder in filter(None, (a.digit3, a.local, original, a.local_residual)):
        record = load_json(folder / "result.json")["manifest"]
        assert record["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        assert record["smoke"] == a.smoke
        inputs = folder / "inputs.json"
        assert sha256(inputs) == record["inputs_sha256"]
        seen.update(excluded_input_ids(load_json(inputs)))
        hashes[str(inputs)] = sha256(inputs)
    inputs = original / "discovery_inputs.json"
    seen.update(excluded_input_ids(load_json(inputs)))
    hashes[str(inputs)] = sha256(inputs)
    plan = load_json(original / "plan.json")
    path, plans = plan["path"], plan["plans"]
    candidates = alternatives(plans)
    targets = []
    for bit in (0, 1):
        subset = sorted(
            [
                r
                for r in prior["exact_contexts"]
                if r["carry"] == bit and r["exact"]["component_joint"] / r["n"] < 0.95
            ],
            key=lambda r: (r["exact"]["component_joint"] / r["n"], r["states"]),
        )
        targets.extend((bit, tuple(r["states"])) for r in subset[:4])
    if a.smoke:
        targets = [(0, (10, 9, 8, 9)), (1, (8, 10, 10, 8))]
    a.out.mkdir(exist_ok=False, parents=True)
    cases, discovery = [], {}
    for i, (bit, pattern) in enumerate(targets):
        case = sample(data, bit, pattern, 4 if a.smoke else 24, "discovery", 1857331 + i, seen)
        seen.update(i for r in case["input_ids"] for i in r)
        cases.append(case)
        arm = build_arm(data, world, enc, state, comps, 4, case)
        discovery[i] = {
            name: forward(probe(arm), flatten(routes(arm, path, c, pattern)), ordered=True)[0]
            for name, c in candidates.items()
        }
    ranks = {
        name: rank([(discovery[i][name], carry(*cell)) for i, cell in enumerate(targets)])
        for name in candidates
    }
    selected = max(ranks, key=ranks.get)
    config = a.out / "plan.json"
    write(
        config,
        dict(
            selected=selected,
            scores=ranks,
            cells=targets,
            variants=candidates,
            protocol_sha256=sha256(STUDY / "RESIDUAL.md"),
        ),
    )
    config.chmod(0o444)
    write(a.out / "discovery.json", discovery)
    print("precedence discovery", ranks, selected, flush=True)
    held_out, values, pair_rows = [], [], []
    for i, (bit, pattern) in enumerate(targets):
        case = sample(data, bit, pattern, 4 if a.smoke else 32, "confirmation", 79918912 + i, seen)
        seen.update(i for r in case["input_ids"] for i in r)
        cases.append(case)
        held_out.append(case)
        arm = build_arm(data, world, enc, state, comps, 4, case)
        paired = {"cells": {**case["cells"], "ER": case["cells"]["J1"]}}
        native = build_arm(data, world, enc, state, comps, 4, paired)
        out, comparisons, controls = measure(
            arm, native, path, candidates[selected], case, assoc["carry_propagation"], detailed=True
        )
        out["original"] = forward(
            probe(arm), flatten(routes(arm, path, plans, pattern)), ordered=True
        )[0]
        out.update(finite_diagnostics(arm, path, plans, pattern, [(1, "k_proj"), (1, "v_proj")]))
        values.append(out)
        pair_rows.append((bit, comparisons))
        write(
            a.out / f"cell_{i:02d}.json",
            dict(outputs=out, mediation=comparisons, controls=controls),
        )
        print(
            "precedence heldout",
            bit,
            pattern,
            {
                name: int((out[name][:, 1] == carry(bit, pattern)).sum())
                for name in (
                    "original",
                    "component_joint",
                    "joint_native_coefficients",
                    "native_KV_at_E",
                )
            },
            flush=True,
        )
    inputs = a.out / "inputs.json"
    write(inputs, cases)
    results = bootstrap_outputs(held_out, values) if held_out else {}
    results["precedence_pairs"] = summarize_precedence(pair_rows)
    manifest.update(
        smoke=a.smoke, inputs_sha256=sha256(inputs), plan_sha256=sha256(config), prior_inputs=hashes
    )
    write(a.out / "result.json", dict(manifest=manifest, selected=selected, **results))


if __name__ == "__main__":
    main()
