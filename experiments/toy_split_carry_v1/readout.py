"""One bounded receiver extension for an otherwise supported generation role."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_completion_v1.cases import excluded_input_ids
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_mechanism_v1.edits import encoded, make_cube
from experiments.toy_mechanism_v1.run import convert, ranks, stable_rank

from .cases import add_generation_controls, joined_cubes, multi_cases
from .global_probe import build_arm, test_motif
from .local import confirm, generation
from .run import MODEL, STUDY, history, measure_edges


def restore(case):
    case["cells"] = {k: tuple(torch.tensor(v) for v in pair) for k, pair in case["cells"].items()}
    for k in (
        "source_changed_d",
        "gen_identity_available",
        "gen_high_available",
        "transit_edit_mode",
    ):
        case[k] = torch.tensor(case[k])
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "discovery", "local", "global", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, assoc, _, receipt = load_setup(a)
    import data

    g = vars(a)["global"]
    plan_file = a.discovery / "plan.json"
    sealed = load_json(plan_file)
    local = load_json(a.local / "result.json")
    motifs = load_json(g / "result.json")
    assert (
        sha256(plan_file) == local["manifest"]["plan_sha256"] == motifs["manifest"]["plan_sha256"]
    )
    seen, previous = history()
    for folder, manifest in (
        (a.discovery, sealed["manifest"]),
        (a.local, local["manifest"]),
        (g, motifs["manifest"]),
    ):
        path = folder / "inputs.json"
        assert sha256(path) == manifest["inputs_sha256"]
        seen.update(excluded_input_ids(load_json(path)))
        previous[str(path)] = sha256(path)
    ordered_digits = [
        r["digit"]
        for r in local["rows"]
        if not r["generate"]["generation_role"]
        and r["generate"]["estimates"]["combined_digit"]["mean"] < 0.95
        and all(v["ci95"][0] > 0 for v in r["generate"]["checks"].values())
    ]
    if a.smoke:
        positions = [3, 4]
        ordered_digits = [3]
    else:
        positions = [
            r["digit"]
            for r in local["rows"]
            if r["generate"]["generation_role"] and not r["generate"]["receiver_connected"]
        ] + ordered_digits
    if not positions:
        raise SystemExit("No supported generation role requires this readout extension")
    past = {c["digit"]: restore(c) for c in load_json(a.discovery / "inputs.json")}
    base = sealed["path"]
    selected = {}
    for digit in positions:
        item = sealed["plans"][str(digit)]
        cube = make_cube(MODEL, world, comps, encoded(data, world, enc, state, past[digit]))
        if digit in ordered_digits:
            selected[str(digit)] = dict(
                group=base["receiver"], score=None, alternatives=[], edges=[], ordered=True
            )
            continue
        query = base["receiver"][0][3]
        layer = base["receiver"][0][0]
        rank, edges = ranks(cube, base["relay"], [query], 10)
        additions = stable_rank(
            {k: v for k, v in rank.items() if k[:2] == (layer, "o_proj")}, 6, base["receiver"]
        )
        if not additions:
            additions = []
        choices = [base["receiver"] + base["relay"]]
        if additions:
            choices.append(choices[0] + additions)
        scored = []
        for group in choices:
            changed = {**base, "receiver": group, "relay": []}
            v, _ = generation(
                cube, item["keys"], item["generate"], changed, assoc["carry_propagation"]
            )
            score = min(
                (v["receiver_block"] - 0.20 * v["generate_increment"]).mean(),
                (v["lesion_restore"] - 0.20 * v["lesion_loss"]).mean(),
            )
            scored.append(dict(group=group, score=float(score)))
        winner = max(scored, key=lambda x: x["score"])
        selected[str(digit)] = dict(
            **winner,
            ordered=False,
            alternatives=scored,
            edges=[edges[n] for n in additions if n in winner["group"]],
        )
        print(
            "readout discovery",
            digit,
            [(len(r["group"]), round(r["score"], 3)) for r in scored],
            flush=True,
        )
    a.out.mkdir(parents=True, exist_ok=False)
    frozen = a.out / "plan.json"
    write_json(
        frozen,
        convert(
            dict(
                plans=selected,
                original_sha256=sha256(plan_file),
                protocol_sha256=sha256(STUDY / "READOUT.md"),
            )
        ),
    )
    frozen.chmod(0o444)
    rows, inputs = [], []
    for digit in positions:
        item = sealed["plans"][str(digit)]
        selected_item = selected[str(digit)]
        example = joined_cubes(data, 8 if a.smoke else 48, digit, 671523 + digit, seen)
        add_generation_controls(data, example, "confirmation", seen, 118031 + digit)
        seen.update(i for row in example["input_ids"] for i in row)
        inputs.append(example)
        cube = make_cube(MODEL, world, comps, encoded(data, world, enc, state, example))
        ordered = selected_item.get("ordered", False)
        changed = {
            **base,
            "receiver": selected_item["group"],
            "relay": base["relay"] if ordered else [],
        }
        result = confirm(cube, changed, item, example, assoc["carry_propagation"], ordered=ordered)[
            "generate"
        ]
        edges = measure_edges(cube, {"receiver_to_mlp": selected_item["edges"]})
        row = dict(
            digit=digit, **{k: v for k, v in result.items() if k != "raw"}, selector=selected_item
        )
        dest = a.out / f"M4_digit{digit}.json"
        write_json(dest, convert(dict(**row, raw=result["raw"], edges=edges)))
        rows.append(dict(**row, raw_file=dest.name, raw_sha256=sha256(dest)))
        print("readout confirm", digit, row["supported"], row["receiver_connected"], flush=True)
    retry = []
    failed_motifs = [r["motif"] for r in motifs["rows"] if not r["complete"]]
    if a.smoke:
        failed_motifs = [(2, 4, 10, 8)]
    for index, motif in enumerate(failed_motifs):
        case = multi_cases(data, tuple(motif), 8 if a.smoke else 48, 481826 + index, seen)
        seen.update(i for row in case["input_ids"] for i in row)
        inputs.append(case)
        arm = build_arm(data, world, enc, state, comps, MODEL, case)
        for mode in ("additive", "ordered", "joint_donor", "kill_content"):
            result = test_motif(
                arm, base, sealed["plans"], case, assoc["carry_propagation"], mode=mode
            )
            file = a.out / f"joint_{index}_{mode}.json"
            write_json(file, convert(result))
            retry.append(
                {k: v for k, v in result.items() if k != "raw"}
                | dict(raw_file=file.name, raw_sha256=sha256(file))
            )
            print("joint follow-up", motif, mode, result["complete"], flush=True)
    inputs_file = a.out / "inputs.json"
    write_json(inputs_file, convert(inputs))
    receipt.update(
        smoke=a.smoke,
        plan_sha256=sha256(frozen),
        inputs_sha256=sha256(inputs_file),
        prior_sha256=previous,
    )
    write_json(
        a.out / "result.json",
        convert(dict(manifest=receipt, plans=selected, rows=rows, joint_followup=retry)),
    )


if __name__ == "__main__":
    main()
