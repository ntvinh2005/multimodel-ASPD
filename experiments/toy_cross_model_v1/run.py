"""One seed-2 cross-model discovery and fresh confirmation round."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_complex_v1.run import load_setup
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_m4_circuit_v1.digit3 import case_inputs
from experiments.toy_mechanism_v1.edits import encoded, make_cube

from .measure import measure
from .selection import DIGITS, MODELS, STUDY, archive, choose_source, relay_group, select


def make_cases(data, world, enc, state, seen, digits, count, split, seed):
    examples, prepared = {}, {}
    for digit in digits:
        case = case_inputs(data, digit, count, split, seed + digit, seen)
        examples[digit] = case
        prepared[digit] = encoded(data, world, enc, state, case)
    return examples, prepared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    world, enc, state, comps, _, associations, _, manifest = load_setup(a)
    seen, prior_hashes, inherited, relays = archive()
    import data

    digits, models = ((2,), (1, 6)) if a.smoke else (DIGITS, MODELS)
    discovery, prepared = make_cases(
        data,
        world,
        enc,
        state,
        seen,
        digits,
        8 if a.smoke else 24,
        "discovery",
        1441403 if a.smoke else 10260547,
    )
    assoc = associations["carry_propagation"]
    a.out.mkdir(parents=True, exist_ok=False)
    selected = {}
    for m in models:
        old = inherited[str(m)]
        cubes = {d: make_cube(m, world, comps, prepared[d]) for d in digits}
        source, tried = choose_source(cubes, old)
        relay, relay_origin = relay_group(cubes[digits[0]], old, relays, m)
        path = {**old, "A": source, "relay": relay}
        contexts = {d: select(cubes[d], path, d, assoc) for d in digits}
        singleton_digit = max(
            digits, key=lambda d: max(x["score"] for x in contexts[d]["scores"]["combine"])
        )
        selected[m] = dict(
            source=source,
            receiver=path["receiver"],
            relay=relay,
            archived_basis=old["archived_basis"],
            relay_origin=relay_origin,
            source_choices=tried,
            digits=contexts,
            singleton_digit=singleton_digit,
        )
        print(
            "discovery",
            m,
            [
                (d, [len(contexts[d][k]) for k in ("propagate", "generate", "combine")])
                for d in digits
            ],
            "receiver singleton digit",
            singleton_digit,
            flush=True,
        )
    plan = a.out / "plan.json"
    write(plan, dict(models=selected, protocol_sha256=sha256(STUDY / "PROTOCOL.md")))
    plan.chmod(0o444)
    validation, prepared = make_cases(
        data,
        world,
        enc,
        state,
        seen,
        digits,
        8 if a.smoke else 48,
        "confirmation",
        2718004 if a.smoke else 15230621,
    )
    inputs = a.out / "inputs.json"
    write(inputs, [*discovery.values(), *validation.values()])
    output = []
    for m, selection in selected.items():
        path = dict(A=selection["source"], receiver=selection["receiver"], relay=selection["relay"])
        for d, point in selection["digits"].items():
            cube = make_cube(m, world, comps, prepared[d])
            result = measure(
                cube,
                path,
                point,
                validation[d],
                assoc,
                test_singletons=(d == selection["singleton_digit"]),
            )
            dest = a.out / f"M{m}_digit{d}.json"
            write(dest, result)
            output.append(
                dict(
                    model=m,
                    digit=d,
                    roles=result["roles"],
                    raw_file=dest.name,
                    raw_sha256=sha256(dest),
                )
            )
            print("confirmed", m, d, [k for k, v in result["roles"].items() if v], flush=True)
    manifest.update(
        smoke=a.smoke,
        prior_archive_sha256=prior_hashes,
        inputs_sha256=sha256(inputs),
        plan_sha256=sha256(plan),
        models=list(models),
        digits=list(digits),
        discovery_tuples_per_digit=(8 if a.smoke else 24),
        confirmation_tuples_per_digit=(8 if a.smoke else 48),
    )
    write(a.out / "result.json", dict(manifest=manifest, rows=output))


if __name__ == "__main__":
    main()
