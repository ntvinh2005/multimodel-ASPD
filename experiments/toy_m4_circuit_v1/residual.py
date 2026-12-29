"""Test one source partition and one earlier restoration route on new M4 tuples."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import context_parents
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.edits import encoded, make_cube, view
from experiments.toy_mechanism_v1.operand_mediation import measure as operand_mediation
from experiments.toy_mechanism_v1.stats import draws
from experiments.toy_split_carry_v1.run import measure_edges

from .common import STUDY, inputs_and_plan, write
from .digit3 import case_inputs
from .local_deps import source_score, source_set


def route_score(result):
    return min(role["checks"]["rescue"]["mean"] for role in result["confirmation"].values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "digit3", "local", "global", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, assoc, _, manifest = load_setup(a)
    import data

    seen, hashes, base, _ = inputs_and_plan()
    for folder in (a.digit3, a.local, vars(a)["global"]):
        previous = load_json(folder / "result.json")
        manifest_source = previous["manifest"]
        assert manifest_source["smoke"] == a.smoke
        assert manifest_source["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        file = folder / "inputs.json"
        assert sha256(file) == manifest_source["inputs_sha256"]
        seen.update(excluded_input_ids(load_json(file)))
        hashes[str(file)] = sha256(file)
        if "discovery_sha256" in manifest_source:
            file = folder / "discovery_inputs.json"
            assert sha256(file) == manifest_source["discovery_sha256"]
            seen.update(excluded_input_ids(load_json(file)))
            hashes[str(file)] = sha256(file)
    local = load_json(a.local / "plan.json")
    source, receiver = local["source"]["source"], local["source"]["receiver"]
    operand, transit = local["operand"]["operand"], local["operand"]["transit"]
    plans = base["plans"]
    narrowed = [n for n in source if n[:2] != [1, "k_proj"]]
    earlier = [n for n in plans["4"]["generate"] if n[0] == 0]
    selection, cases = {}, []
    association = assoc["carry_propagation"]
    a.out.mkdir(parents=True, exist_ok=False)
    for digit in (2, 4):
        case = case_inputs(data, digit, 8 if a.smoke else 32, "discovery", 4413721 + digit, seen)
        cases.append(case)
        cube = make_cube(4, world, comps, encoded(data, world, enc, state, case))
        if digit == 2:
            rows = [
                source_set(cube, case, s, receiver, plans, association)[0]
                for s in (source, narrowed)
            ]
            preferred = source_score(rows[1]) > source_score(rows[0]) and all(
                rows[1]["exact"][d] >= rows[0]["exact"][d] for d in ("0", "1")
            )
            selection["source"] = dict(selected=preferred, options=[source, narrowed], scores=rows)
            continue
        boots = draws(case["source_changed_d"].numpy())
        rows = [
            operand_mediation(cube, operand, t, association, boots)
            for t in (transit, transit + earlier)
        ]
        preferred = route_score(rows[1]) > max(0, route_score(rows[0]))
        selected_edges = []
        arm = view(cube, "c1s9")
        for node in operand:
            nominations = []
            for target in earlier:
                field = context_parents(
                    arm.tap,
                    arm.comps,
                    arm.gates["ER"],
                    tuple(target[:2]),
                    target[2],
                    arm.tokens["ER"],
                    target[3],
                )
                matrix = tuple(node[:2])
                if matrix in field:
                    effect = field[matrix][:, node[3], node[2]]
                    nominations.append(
                        dict(
                            source=node,
                            target=target,
                            rank=float(effect.abs().mean()),
                            signed_e=float(effect.mean()),
                        )
                    )
            selected_edges += sorted(nominations, key=lambda e: -e["rank"])[:3]
        selection["operand"] = dict(
            selected=preferred,
            options=[transit, transit + earlier],
            edges=selected_edges,
            scores=[r["confirmation"] for r in rows],
        )
    plan = a.out / "plan.json"
    write(plan, dict(**selection, protocol_sha256=sha256(STUDY / "RESIDUAL.md")))
    plan.chmod(0o444)
    print("residual discovery", [(k, v["selected"]) for k, v in selection.items()], flush=True)
    confirmed = {}
    for digit, role in ((2, "source"), (4, "operand")):
        choice = selection[role]
        if not choice["selected"]:
            continue
        case = case_inputs(data, digit, 8 if a.smoke else 64, "confirmation", 1980047 + digit, seen)
        cases.append(case)
        cube = make_cube(4, world, comps, encoded(data, world, enc, state, case))
        if digit == 2:
            result, raw = source_set(cube, case, narrowed, receiver, plans, association)
            confirmed[role] = result
            write(a.out / "source.json", dict(result=result, raw=raw))
            continue
        result = operand_mediation(
            cube, operand, transit + earlier, association, draws(case["source_changed_d"].numpy())
        )
        confirmed[role] = result["confirmation"]
        raw_edges = measure_edges(cube, {"earlier_E4": choice["edges"]})
        write(a.out / "operand.json", dict(**result, finite_edges=raw_edges))
    inputs = a.out / "inputs.json"
    write(inputs, cases)
    manifest.update(
        smoke=a.smoke, inputs_sha256=sha256(inputs), plan_sha256=sha256(plan), prior_inputs=hashes
    )
    write(
        a.out / "result.json", dict(manifest=manifest, discovery=selection, confirmation=confirmed)
    )
    print("residual confirm", list(confirmed), flush=True)


if __name__ == "__main__":
    main()
