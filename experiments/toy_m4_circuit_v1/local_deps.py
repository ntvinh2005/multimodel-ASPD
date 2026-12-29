"""Targeted source-carry and earlier-operand dependence in M4."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import context_parents
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.edits import (
    bank_group,
    controls_for,
    edits,
    encoded,
    factorial,
    make_cube,
    source_tests,
    view,
)
from experiments.toy_mechanism_v1.operand_mediation import measure as operand_mediation
from experiments.toy_mechanism_v1.stats import draws, statistics, summary
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank
from experiments.toy_split_carry_v1.run import measure_edges

from .common import PREVIOUS, STUDY, inputs_and_plan, probe, write
from .digit3 import case_inputs


def source_set(cube, case, source, receiver, plans, assoc):
    raw = source_tests(cube, source, receiver)
    variants = {}
    for off in (8, 10):
        variants[off], _ = factorial(
            cube, source, plans["2"]["keys"], receiver, [], [], off, assoc, singles=False
        )
    result = statistics(raw, variants, case, {})["8"]
    output = {
        k: result[k]
        for k in ("carry_detection", "carry_criteria", "carry_by_operand", "carry_effects")
    }
    exact = {}
    for bit in (0, 1):
        arm = probe(view(cube, f"c{bit}s9"))
        donor = f"c{1 - bit}s9"
        prediction = run_edit(arm, inject=edits(arm, bank_group(arm, source), donor))[0][:, 1]
        exact[str(bit)] = int((prediction == 1 - bit).sum())
    output["exact"] = exact
    output["n"] = len(case["input_ids"])
    return output, raw


def source_score(outcome):
    return min(
        estimate["mean"] for bit in outcome["carry_criteria"].values() for estimate in bit.values()
    )


def nominate(cube, transit, token):
    proposals = {}
    for label in ("c1s9", "c0s10"):
        arm = view(cube, label)
        for target in transit[:3] + [n for n in transit if n[1] == "v_proj"][:2]:
            matrix = (0, "k_proj")
            field = context_parents(
                arm.tap,
                arm.comps,
                arm.gates["ER"],
                tuple(target[:2]),
                target[2],
                arm.tokens["ER"],
                target[3],
            )[matrix][:, token]
            importance = field.abs().mean(0)
            for i in torch.topk(importance, 4).indices.tolist():
                if importance[i] <= 1e-7:
                    continue
                node = (*matrix, i, token)
                row = dict(
                    source=node,
                    target=target,
                    rank=float(importance[i]),
                    signed_e=float(field[:, i].mean()),
                )
                if node not in proposals or row["rank"] > proposals[node]["rank"]:
                    proposals[node] = row
    return proposals


def generate_mediation(cube, nodes, targets, association, boots):
    effects, controls = {}, {}
    for label in ("c0s9", "c0s10"):
        arm = probe(view(cube, label))
        source = bank_group(arm, nodes)[0]
        receiver = bank_group(arm, targets)[0]
        lesion = (bank(source),)
        cut, reads = run_edit(arm, lesion=lesion, capture=receiver)
        restored = run_edit(
            arm, lesion=lesion, clamp=(bank(receiver, clean_coeff(arm, receiver)),)
        )[0]
        norm = run_edit(
            arm,
            lesion=lesion,
            clamp=(bank(receiver, clean_coeff(arm, receiver), unit_random(receiver, 571289)),),
        )[0]
        replay = run_edit(arm, clamp=(bank(receiver, reads),))[0]
        directions, controls[label] = controls_for(
            arm, lesion, association, [tuple(n[:3]) for n in nodes + targets]
        )
        effects[label] = dict(
            native=run_edit(arm)[0],
            ablated=cut,
            restored=restored,
            replay=replay,
            norm_restore=norm,
            **{
                name: run_edit(arm, lesion=control)[0]
                for name, control in zip(("irrelevant", "learned", "norm"), directions, strict=True)
            },
        )
    interaction = {
        name: effects["c0s10"][name][:, 0] - effects["c0s9"][name][:, 0]
        for name in effects["c0s10"]
    }
    loss = interaction["native"] - interaction["ablated"]
    restoration = interaction["restored"] - interaction["ablated"]
    decisions = dict(
        loss=loss - 0.10 * interaction["native"],
        restoration=restoration - 0.20 * loss,
        restoration_control=interaction["restored"] - interaction["norm_restore"],
        replay=interaction["native"] - interaction["replay"],
    )
    decisions.update(
        {
            name: interaction[name] - interaction["ablated"]
            for name in ("irrelevant", "learned", "norm")
        }
    )
    stats = {k: summary(v, boots) for k, v in decisions.items()}
    output = dict(
        confirmed=all(v["ci95"][0] > 0 for v in stats.values()),
        checks=stats,
        effects={
            k: summary(v, boots)
            for k, v in (interaction | dict(loss=loss, restored_effect=restoration)).items()
        },
        exact={k: int((v[:, 1] == 1).sum()) for k, v in effects["c0s10"].items()},
    )
    return output, dict(per_cell=effects, controls=controls)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "out", "digit3"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, associations, _, meta = load_setup(a)
    import data

    seen, hashes, base, _ = inputs_and_plan()
    previous = load_json(a.digit3 / "result.json")
    input_path = a.digit3 / "inputs.json"
    assert sha256(input_path) == previous["manifest"]["inputs_sha256"]
    assert previous["manifest"]["smoke"] == a.smoke
    seen.update(excluded_input_ids(load_json(input_path)))
    hashes[str(input_path)] = sha256(input_path)
    path, plans = base["path"], base["plans"]
    ref = load_json(PREVIOUS / "summary.json")
    query = [n for r in ref["branch_readout"] if r["supported"] for n in r["selector"]["group"]]
    extended_r = [
        list(n)
        for n in sorted(set(map(tuple, path["receiver"] + [n for n in query if n[1] == "o_proj"])))
    ]
    assoc = associations["carry_propagation"]
    a.out.mkdir(parents=True, exist_ok=False)
    cases, discovery = [], {}
    for digit in (2, 4):
        case = case_inputs(data, digit, 8 if a.smoke else 24, "discovery", 787113 + digit, seen)
        cases.append(case)
        discovery[digit] = make_cube(4, world, comps, encoded(data, world, enc, state, case))
    candidates = []
    v_only = [n for n in path["A"] if n[1] == "v_proj"]
    for sender, receiver in (
        (path["A"], path["receiver"]),
        (path["A"], extended_r),
        (v_only, extended_r),
    ):
        out, _ = source_set(discovery[2], cases[0], sender, receiver, plans, assoc)
        candidates.append(
            dict(source=sender, receiver=receiver, discovery=out, score=source_score(out))
        )
    chosen = max(candidates, key=lambda x: x["score"])
    keys = plans["4"]["keys"]
    generator = [n for n in plans["4"]["generate"] if n[1] == "v_proj"]
    known = [0, "k_proj", 182, data.dpos(4)]
    edges = nominate(discovery[4], keys + generator, known[3])
    ranked = sorted((x for x in edges if x != tuple(known)), key=lambda k: -edges[k]["rank"])[:3]
    tested = []
    boots = draws(cases[1]["source_changed_d"].numpy())
    for group in ([known], [known] + [list(n) for n in ranked]):
        for downstream in (keys, keys + generator):
            out = operand_mediation(discovery[4], group, downstream, assoc, boots)
            score = min(
                v["mean"]
                for state in out["confirmation"].values()
                for v in state["checks"].values()
            )
            tested.append(dict(operand=group, transit=downstream, score=score))
    route = max(tested, key=lambda x: x["score"])
    frozen = a.out / "plan.json"
    write(
        frozen,
        dict(
            source=chosen,
            source_choices=candidates,
            routes=tested,
            operand=route,
            protocol_sha256=sha256(STUDY / "GLOBAL.md"),
        ),
    )
    frozen.chmod(0o444)

    rows = {}
    for digit in (2, 4):
        case = case_inputs(
            data, digit, 8 if a.smoke else 64, "confirmation", 86271642 + digit, seen
        )
        cases.append(case)
        cube = make_cube(4, world, comps, encoded(data, world, enc, state, case))
        if digit == 2:
            result, raw = source_set(cube, case, chosen["source"], chosen["receiver"], plans, assoc)
            accepted = {tuple(n) for n in chosen["source"]}
            receiver = {tuple(n) for n in chosen["receiver"]}
            source_edges = [
                e
                for e in path["A_edges"]
                if tuple(e["source"]) in accepted and tuple(e["target"]) in receiver
            ][:6]
            write(
                a.out / "source.json",
                dict(
                    result=result,
                    raw=raw,
                    finite_edges=measure_edges(cube, {"units_E1": source_edges}),
                ),
            )
            rows["source"] = result
            print("digit 2 source", result["carry_detection"], flush=True)
        else:
            boots = draws(case["source_changed_d"].numpy())
            operand = operand_mediation(cube, route["operand"], route["transit"], assoc, boots)
            generation, raw = generate_mediation(
                cube, route["operand"], keys + generator, assoc, boots
            )
            selected = [e for n, e in edges.items() if list(n) in route["operand"]]
            write(
                a.out / "operand.json",
                dict(
                    propagation=operand,
                    generation=generation,
                    raw_generation=raw,
                    finite_edges=measure_edges(cube, {"operand_D4": selected}),
                ),
            )
            rows.update(operand=operand["confirmation"], operand_generate=generation)
            print(
                "digit 4 operand",
                {k: v["confirmed"] for k, v in operand["confirmation"].items()},
                generation["confirmed"],
                flush=True,
            )
    inputs = a.out / "inputs.json"
    write(inputs, cases)
    meta.update(
        smoke=a.smoke, inputs_sha256=sha256(inputs), plan_sha256=sha256(frozen), prior_inputs=hashes
    )
    write(
        a.out / "result.json",
        dict(
            manifest=meta,
            source_supported=rows["source"]["carry_detection"],
            selected_source=chosen["source"],
            path=route,
            **rows,
        ),
    )


if __name__ == "__main__":
    main()
