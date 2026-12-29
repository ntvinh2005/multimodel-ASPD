"""Test one neighboring-operator extension for M4's digit-3 generation role."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.edits import (
    bank_group,
    encoded,
    make_cube,
    operator_receipt,
    view,
)
from experiments.toy_mechanism_v1.run import convert, ranks, stable_rank

from .cases import add_generation_controls, joined_cubes, multi_cases
from .global_probe import build_arm, test_motif
from .local import confirm, correct, generation, transfers
from .readout import restore
from .run import MODEL, STUDY, history, measure_edges


def recurring(plans):
    counts = Counter(
        tuple(n[:3])
        for digit in (2, 4, 5)
        for n in plans[str(digit)]["generate"]
        if n[3] == 11 - digit
    )
    return {(*n, 8) for n, count in counts.items() if count >= 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "discovery", "local", "global", "readout", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, assoc, _, receipt = load_setup(a)
    import data

    study = a.discovery / "plan.json"
    sealed = load_json(study)
    path, plans = sealed["path"], sealed["plans"]
    seen, prior = history()
    for folder, name in (
        (a.discovery, "plan.json"),
        (a.local, "result.json"),
        (vars(a)["global"], "result.json"),
        (a.readout, "result.json"),
    ):
        manifest = load_json(folder / name)["manifest"]
        assert manifest["checkpoint_sha256"] == receipt["checkpoint_sha256"]
        assert manifest["smoke"] == a.smoke
        inputs = folder / "inputs.json"
        assert sha256(inputs) == manifest["inputs_sha256"]
        seen.update(excluded_input_ids(load_json(inputs)))
        prior[str(inputs)] = sha256(inputs)
    previous = load_json(a.local / "result.json")
    if not a.smoke:
        assert {r["digit"] for r in previous["rows"] if r["generate"]["generation_role"]} == {
            2,
            4,
            5,
        }
    original = plans["3"]
    case = restore(next(r for r in load_json(a.discovery / "inputs.json") if r["digit"] == 3))
    cube = make_cube(MODEL, world, comps, encoded(data, world, enc, state, case))
    scores, edges = ranks(cube, path["receiver"], [8], 10)
    available = recurring(plans)
    added = stable_rank(
        {n: v for n, v in scores.items() if n in available}, 4, original["generate"]
    )
    scored = []
    for group in (original["generate"], original["generate"] + added):
        arm = view(cube, "c0s9")
        banks = bank_group(arm, original["keys"] + group)
        digit = correct(arm, transfers(arm, banks, "c0s10", False), 1)
        margin, _ = generation(cube, original["keys"], group, path)
        scored.append(
            dict(
                group=group,
                correct=int(digit.sum()),
                n=len(digit),
                increment=float(margin["generate_increment"].mean()),
            )
        )
    old, new = scored
    selected = bool(
        added and new["correct"] > old["correct"] and new["increment"] >= 0.9 * old["increment"]
    )
    a.out.mkdir(parents=True, exist_ok=False)
    frozen = a.out / "plan.json"
    selected_edges = [edges[tuple(n)] for n in added if tuple(n) in edges]
    write_json(
        frozen,
        convert(
            dict(
                selected=selected,
                scored=scored,
                additions=added,
                edges=selected_edges,
                original_sha256=sha256(study),
                protocol_sha256=sha256(STUDY / "DIGIT3.md"),
            )
        ),
    )
    frozen.chmod(0o444)
    print(
        "digit-3 discovery", [(r["correct"], r["increment"]) for r in scored], selected, flush=True
    )
    rows, joint, cases = [], [], []
    if selected:
        n = 8 if a.smoke else 48
        example = joined_cubes(data, n, 3, 4512139, seen)
        add_generation_controls(data, example, "confirmation", seen, 531113)
        cases.append(example)
        seen.update(i for row in example["input_ids"] for i in row)
        cube = make_cube(MODEL, world, comps, encoded(data, world, enc, state, example))
        changed = {**original, "generate": new["group"]}
        tested = confirm(cube, path, changed, example, assoc["carry_propagation"])
        result = tested["generate"]
        row = dict(digit=3, group=new["group"], **{k: v for k, v in result.items() if k != "raw"})
        raw = a.out / "M4_digit3.json"
        write_json(
            raw,
            convert(
                dict(
                    **row,
                    raw=result["raw"],
                    controls=tested["controls"],
                    operators=operator_receipt(cube, new["group"], "c0s9", "c0s10"),
                    edges=measure_edges(cube, {"additional_generate": selected_edges}),
                )
            ),
        )
        rows.append(dict(**row, raw_file=raw.name, raw_sha256=sha256(raw)))
        print(
            "digit-3 confirmation",
            result["supported"],
            result["estimates"]["combined_digit"]["mean"],
            flush=True,
        )
        if result["supported"]:
            motif = (3, 5, 10, 8)
            case = multi_cases(data, motif, n, 9001548, seen)
            cases.append(case)
            arm = build_arm(data, world, enc, state, comps, MODEL, case)
            row = test_motif(
                arm,
                path,
                {**plans, "3": changed},
                case,
                assoc["carry_propagation"],
                mode="kill_content",
            )
            raw = a.out / "M4_3_5_generate_kill.json"
            write_json(raw, convert(row))
            joint.append(
                {k: v for k, v in row.items() if k != "raw"}
                | dict(raw_file=raw.name, raw_sha256=sha256(raw))
            )
            print("digit-3 joint confirmation", row["complete"], flush=True)
    inputs = a.out / "inputs.json"
    write_json(inputs, convert(cases))
    receipt.update(
        smoke=a.smoke, inputs_sha256=sha256(inputs), plan_sha256=sha256(frozen), prior_sha256=prior
    )
    write_json(
        a.out / "result.json",
        convert(
            dict(
                manifest=receipt,
                rows=rows,
                joint_followup=joint,
                selected=selected,
                discovery=scored,
            )
        ),
    )


if __name__ == "__main__":
    main()
