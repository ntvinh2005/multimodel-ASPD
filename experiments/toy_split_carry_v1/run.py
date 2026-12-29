"""Run the targeted seed-2 M4 split-role and joint-transit experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_completion_v1.core import sequence_edge
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.cases import cubes
from experiments.toy_mechanism_v1.edits import encoded, make_cube, operator_receipt, view
from experiments.toy_mechanism_v1.operand_mediation import measure as operand_mediation
from experiments.toy_mechanism_v1.run import convert, exclude_past, ranks
from experiments.toy_mechanism_v1.stats import draws

from .cases import MOTIFS, add_generation_controls, joined_cubes, multi_cases
from .global_probe import build_arm, test_motif
from .local import confirm, selects_group

STUDY = Path("experiments/toy_split_carry_v1")
PRIOR = Path("experiments/toy_mechanism_v1/results")
DIGITS = (3, 4, 2, 5)
MODEL = 4


def history():
    seen, records = exclude_past()
    for p in sorted(PRIOR.rglob("inputs.json.gz")):
        seen.update(excluded_input_ids(load_json(p)))
        records[str(p)] = sha256(p)
    return seen, records


def local_cases(data, size, split, seen, joined=False):
    rows = {}
    for digit in DIGITS:
        seed = (7319840 if split == "discovery" else 8309410) + digit
        example = (
            joined_cubes(data, size, digit, seed, seen)
            if joined
            else cubes(data, size, digit, split, seed, seen, shams=True)
        )
        add_generation_controls(data, example, split, seen, seed + 71)
        seen.update(i for r in example["input_ids"] for i in r)
        rows[digit] = example
    return rows


def nominate_edges(cube, selected, path):
    pool = [*selected["keys"], *selected["generate"]]
    positions = sorted({x[3] for x in pool})
    _, found = ranks(cube, path["receiver"], positions, 10)
    out = {}
    for role, nodes in (("propagate", selected["keys"]), ("generate", selected["generate"])):
        ranked = [found[tuple(n)] for n in nodes if tuple(n) in found]
        out[role] = sorted(ranked, key=lambda edge: -edge["rank"])[:2]
    return out


def measure_edges(cube, archived):
    by_role = {}
    for name, edges in archived.items():
        used = []
        for e in edges:
            a, b = e["source"], e["target"]
            states = {}
            for label in ("c0s9", "c0s10", "c1s8"):
                arm = view(cube, label)
                measured = sequence_edge(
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
                states[label] = dict(
                    finite=measured["finite_effect"], first_order=measured["first_order_context"]
                )
            used.append(dict(**e, states=states))
        by_role[name] = used
    return by_role


def input_provenance(path, expected):
    assert sha256(path) == expected
    return excluded_input_ids(load_json(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--discovery", type=Path)
    p.add_argument("--plan-sha")
    p.add_argument("--local", type=Path)
    p.add_argument("--global", action="store_true", dest="multi")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--joined-sampler", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, associations, _, receipt = load_setup(a)
    import data

    prior = PRIOR / "discovery/plan.json.gz"
    path = load_json(prior)["plans"][str(MODEL)]
    association = associations["carry_propagation"]
    seen, hashes = history()
    receipt.update(
        prior_plan_sha256=sha256(prior),
        protocol_sha256=sha256(STUDY / "PROTOCOL.md"),
        past_input_sha256=hashes,
        smoke=a.smoke,
    )
    plan = None
    if a.discovery:
        plan_path = a.discovery / "plan.json"
        assert sha256(plan_path) == a.plan_sha
        plan = load_json(plan_path)
        for key in ("seed", "checkpoint_sha256", "protocol_sha256", "prior_plan_sha256", "smoke"):
            assert plan["manifest"][key] == receipt[key]
        receipt["plan_sha256"] = sha256(plan_path)
        seen.update(
            input_provenance(a.discovery / "inputs.json", plan["manifest"]["inputs_sha256"])
        )
    a.out.mkdir(parents=True, exist_ok=False)
    output, inputs = [], []
    if a.joined_sampler:
        assert a.discovery and not a.multi
        receipt["sampler_recovery_sha256"] = sha256(STUDY / "SAMPLER_RECOVERY.md")
    if a.multi:
        assert plan and a.local
        previously = load_json(a.local / "result.json")
        assert previously["manifest"]["plan_sha256"] == receipt["plan_sha256"]
        seen.update(
            input_provenance(a.local / "inputs.json", previously["manifest"]["inputs_sha256"])
        )
        receipt["local_result_sha256"] = sha256(a.local / "result.json")
        for index, motif in enumerate(MOTIFS if not a.smoke else MOTIFS[:2]):
            case = multi_cases(data, motif, 48 if not a.smoke else 8, 1501753 + index, seen)
            seen.update(i for r in case["input_ids"] for i in r)
            inputs.append(case)
            arm = build_arm(data, world, enc, state, comps, MODEL, case)
            row = test_motif(arm, path, plan["plans"], case, association)
            filename = f"motif_{index}.json"
            write_json(a.out / filename, convert(row))
            output.append(
                {k: v for k, v in row.items() if k != "raw"}
                | dict(raw_file=filename, raw_sha256=sha256(a.out / filename))
            )
            print("global", motif, row["complete"], flush=True)
    else:
        split = "confirmation" if plan else "discovery"
        n = 8 if a.smoke else (64 if plan else 32)
        proposals = {}
        cases = local_cases(data, n, split, seen, a.joined_sampler)
        for digit, case in cases.items():
            inputs.append(case)
            cube = make_cube(MODEL, world, comps, encoded(data, world, enc, state, case))
            if not plan:
                item = selects_group(cube, path, digit)
                item["edges"] = nominate_edges(cube, item, path)
                proposals[str(digit)] = item
                print(
                    "discovery",
                    digit,
                    [round(p["score"], 3) for p in item["provenance"]],
                    flush=True,
                )
                continue
            item = plan["plans"][str(digit)]
            row = confirm(cube, path, item, case, association)
            row["digit"] = digit
            row["edges"] = measure_edges(cube, item["edges"])
            row["operators"] = {
                "propagate": operator_receipt(cube, item["keys"], "c1s9", "c1s8"),
                "generate": operator_receipt(cube, item["generate"], "c0s9", "c0s10"),
            }
            upstream = [[0, "k_proj", 182, data.dpos(digit)]]
            row["operand"] = operand_mediation(
                cube, upstream, item["keys"], association, draws(case["source_changed_d"].numpy())
            )
            filename = f"M4_digit{digit}.json"
            write_json(a.out / filename, convert(row))
            detail = {
                k: v
                for k, v in row.items()
                if k not in ("propagate", "generate", "operand", "edges")
            }
            detail.update(
                propagate={
                    k: {label: s for label, s in v.items() if label != "raw"}
                    for k, v in row["propagate"].items()
                },
                generate={k: v for k, v in row["generate"].items() if k != "raw"},
                operand=row["operand"]["confirmation"],
                raw_file=filename,
                raw_sha256=sha256(a.out / filename),
            )
            output.append(detail)
            print(
                "local",
                digit,
                {k: r["supported"] for k, r in row["propagate"].items()},
                row["generate"]["supported"],
                {k: r["confirmed"] for k, r in detail["operand"].items()},
                flush=True,
            )
    inputs_path = a.out / "inputs.json"
    write_json(inputs_path, convert(inputs))
    receipt["inputs_sha256"] = sha256(inputs_path)
    if plan:
        write_json(
            a.out / "result.json", convert(dict(manifest=receipt, rows=output, plans=plan["plans"]))
        )
    else:
        filename = a.out / "plan.json"
        write_json(filename, convert(dict(manifest=receipt, plans=proposals, path=path)))
        filename.chmod(0o444)


if __name__ == "__main__":
    main()
