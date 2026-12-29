"""Resolve the digit-3 generator by a preregistered independent tail-margin contrast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_mechanism_v1.cases import cubes
from experiments.toy_mechanism_v1.edits import (
    bank_group,
    encoded,
    make_cube,
    operator_receipt,
    view,
)
from experiments.toy_split_carry_v1.cases import add_generation_controls, joined_cubes
from experiments.toy_split_carry_v1.local import confirm, forward, transfers
from experiments.toy_split_carry_v1.run import measure_edges, nominate_edges

from .common import STUDY, inputs_and_plan, physical, probe, selected_margin, write


def case_inputs(data, digit, n, split, seed, seen):
    case = (
        joined_cubes(data, n, digit, seed, seen)
        if split == "confirmation"
        else cubes(data, n, digit, split, seed, seen, shams=True)
    )
    add_generation_controls(data, case, split, seen, seed + 733)
    seen.update(i for row in case["input_ids"] for i in row)
    return case


def diagnostic(cube, item, *, ordered=False):
    root = view(cube, "c0s9")
    nets = {
        "L2 E3 key": {(1, "k_proj"): [8]},
        "L2 E3 value": {(1, "v_proj"): [8]},
        "L2 E3 key and value": {(1, "k_proj"): [8], (1, "v_proj"): [8]},
        "L2 query O": {(1, "o_proj"): [12]},
        "L2 query MLP down": {(1, "down_proj"): [12]},
    }
    banks = transfers(root, bank_group(root, item["keys"] + item["generate"]), "c0s10", ordered)
    outputs = {"edited": forward(probe(root), banks, ordered=ordered)[0]}
    for name, matrices in nets.items():
        replacements, native = physical(root, "c0s10", matrices)
        arm = probe(root, replace=replacements)
        outputs[name] = forward(arm, banks, ordered=ordered)[0]
        outputs["native"] = native
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, encoder, state, comps, _, associations, _, manifest = load_setup(a)
    import data

    seen, hashes, base, extension = inputs_and_plan()
    path = base["path"]
    original = base["plans"]["3"]
    added = extension["additions"]
    extended = {**original, "generate": original["generate"] + added}
    a.out.mkdir(exist_ok=False, parents=True)
    discovery = case_inputs(data, 3, 8 if a.smoke else 64, "discovery", 18831165, seen)
    cube = make_cube(4, world, comps, encoded(data, world, encoder, state, discovery))
    original_reads = diagnostic(cube, original)
    extended_reads = diagnostic(cube, extended)
    decision = selected_margin(original_reads["edited"][:, 2], extended_reads["edited"][:, 2])
    winner = extended if decision["selected"] else original
    edges = nominate_edges(cube, winner, path)
    plan = dict(
        decision=decision,
        candidates=[original, extended],
        selected=winner,
        edges=edges,
        discovery_exact=[
            int((r["edited"][:, 1] == 1).sum()) for r in (original_reads, extended_reads)
        ],
        protocol_sha256=sha256(STUDY / "PROTOCOL.md"),
    )
    plan_path = a.out / "plan.json"
    write(plan_path, plan)
    plan_path.chmod(0o444)
    write(a.out / "discovery.json", [original_reads, extended_reads])
    print("D3 discovery", plan["discovery_exact"], decision, flush=True)
    case = case_inputs(data, 3, 8 if a.smoke else 64, "confirmation", 7190584, seen)
    heldout = make_cube(4, world, comps, encoded(data, world, encoder, state, case))
    result = confirm(heldout, path, winner, case, associations["carry_propagation"])
    diagnostics = diagnostic(heldout, winner)
    fail = diagnostics["edited"][:, 1] != 1
    operators = operator_receipt(heldout, winner["generate"], "c0s9", "c0s10")
    effect = result["generate"]
    detail = {}
    for name, values in diagnostics.items():
        detail[name] = dict(
            exact=int(np.sum(values[:, 1] == 1)),
            repaired=int(np.sum(fail & (values[:, 1] == 1))),
            harmed=int(np.sum(~fail & (values[:, 1] != 1))),
        )
    write(
        a.out / "confirmation.json",
        dict(
            tests=result,
            diagnostics=diagnostics,
            operators=operators,
            finite_edges=measure_edges(heldout, edges),
        ),
    )
    write(a.out / "inputs.json", [discovery, case])
    manifest.update(
        smoke=a.smoke,
        plan_sha256=sha256(plan_path),
        prior_inputs=hashes,
        inputs_sha256=sha256(a.out / "inputs.json"),
    )
    write(
        a.out / "result.json",
        dict(
            manifest=manifest,
            decision=plan,
            diagnostic_counts=detail,
            generation={k: v for k, v in effect.items() if k != "raw"},
        ),
    )
    print("D3 confirmation", effect["supported"], detail, flush=True)


if __name__ == "__main__":
    main()
